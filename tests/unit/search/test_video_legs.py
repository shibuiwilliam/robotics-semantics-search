"""Text-to-video query legs added at serving (B-30; ``_orchestrator/video_legs.py``).

Training and serving must run the same legs (invariant 6): a text query whose FINAL profile is
``scene_discovery`` gets ``text_to_video_wrist`` / ``_third`` unless the plan has the key.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from robosearch.schemas import ParsedSearchPlan, QueryVectorKey, RankingProfile, VectorQuery
from robosearch.search import orchestrator as orchestrator_module
from robosearch.search._orchestrator.config import (
    ProfilesConfigError,
    VideoLegsConfig,
    load_profiles_config,
    parse_profiles_config,
)
from robosearch.search._orchestrator.video_legs import add_video_legs, clean_embed_text
from robosearch.search.orchestrator import ExampleQuery
from robosearch.search.query_router import default_router
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    FakeBackend,
    doc,
    make_backend,
    make_orchestrator,
)

WRIST = QueryVectorKey.text_to_video_wrist
THIRD = QueryVectorKey.text_to_video_third
CFG = VideoLegsConfig()
SCENE = RankingProfile.scene_discovery
PLAIN = "tilted metal cylinder"  # no visual cue: the router emits no text_to_video_* itself
REPO = Path(__file__).resolve().parents[3]


def corpus(n: int) -> FakeBackend:
    return make_backend([doc(i, episode=i) for i in range(n)])


def _keys(plan: ParsedSearchPlan) -> list[QueryVectorKey]:
    return [v.key for v in plan.vector_queries]


# ------------------------------------------------------------------------------ pure function
def test_scene_text_plan_gets_both_keys_from_the_lexical_query() -> None:
    plan = ParsedSearchPlan(lexical_query="metal   cylinder", ranking_profile=SCENE)
    out, added = add_video_legs(plan, "ignored when a lexical query exists", CFG)
    assert _keys(out) == [WRIST, THIRD] and added == (WRIST.value, THIRD.value)
    assert all(v.embed_text == "metal cylinder" for v in out.vector_queries)
    assert plan.vector_queries == ()  # the input plan is not mutated


def test_text_is_used_when_the_plan_has_no_lexical_query_and_is_truncated() -> None:
    plan = ParsedSearchPlan(ranking_profile=SCENE)
    out, _ = add_video_legs(plan, "  a\n\tb  " + "x" * 400, VideoLegsConfig(max_embed_chars=20))
    assert out.vector_queries[0].embed_text == "a b " + "x" * 16


@pytest.mark.parametrize(
    "profile", ["sensor_anomaly_debug", "training_data_mining", "sim_config_match"]
)
def test_other_profiles_are_unchanged(profile: str) -> None:
    plan = ParsedSearchPlan(lexical_query="x", ranking_profile=RankingProfile(profile))
    assert add_video_legs(plan, "x", CFG) == (plan, ())


def test_an_existing_key_is_never_replaced_or_duplicated() -> None:
    mine = VectorQuery(key=WRIST, embed_text="router wording")
    plan = ParsedSearchPlan(lexical_query="x", vector_queries=(mine,), ranking_profile=SCENE)
    out, added = add_video_legs(plan, "x", CFG)
    assert out.vector_queries[0] is mine and _keys(out) == [WRIST, THIRD]
    assert added == (THIRD.value,)
    again, none = add_video_legs(out, "x", CFG)
    assert again is out and none == ()  # idempotent
    explicit = VectorQuery(key=THIRD, vector=[1.0, 0.0])
    both = plan.model_copy(update={"vector_queries": (mine, explicit)})
    assert add_video_legs(both, "x", CFG)[0] is both


def test_no_text_means_no_change() -> None:
    plan = ParsedSearchPlan(ranking_profile=SCENE)
    for text in (None, "", "  \n "):
        assert add_video_legs(plan, text, CFG) == (plan, ())


def test_disabled_or_empty_config_adds_nothing() -> None:
    plan = ParsedSearchPlan(lexical_query="x", ranking_profile=SCENE)
    assert add_video_legs(plan, "x", VideoLegsConfig(enabled=False))[0] is plan
    assert add_video_legs(plan, "x", VideoLegsConfig(profiles=()))[0] is plan
    assert add_video_legs(plan, "x", VideoLegsConfig(keys=()))[0] is plan
    only = add_video_legs(plan, "x", VideoLegsConfig(keys=(THIRD,)))[0]
    assert _keys(only) == [THIRD]


def test_clean_embed_text_drops_control_characters() -> None:
    assert clean_embed_text("a\x00b​c\r\nd", 50) == "a bc d"


def test_config_rejects_non_video_keys_and_duplicates() -> None:
    with pytest.raises(ValidationError):
        VideoLegsConfig(keys=(QueryVectorKey.text_to_text_emb,))
    with pytest.raises(ValidationError):
        VideoLegsConfig(keys=(WRIST, WRIST))
    with pytest.raises(ValidationError):
        VideoLegsConfig(profiles=(RankingProfile.scene_discovery,) * 2)


# ------------------------------------------------------------------------------ config files
def test_repository_config_is_on_for_scene_discovery_only() -> None:
    cfg = load_profiles_config().video_legs
    assert cfg.enabled and cfg.profiles == (RankingProfile.scene_discovery,)
    assert cfg.keys == (WRIST, THIRD) and cfg.max_embed_chars == 300


def test_serving_config_matches_the_router_limit_and_the_ltr_collection_config() -> None:
    serving = load_profiles_config().video_legs
    router = yaml.safe_load((REPO / "configs/search/router.yaml").read_text(encoding="utf-8"))
    assert serving.max_embed_chars == router["limits"]["max_embed_chars"]
    ltr = yaml.safe_load((REPO / "configs/ltr/video_legs.yaml").read_text(encoding="utf-8"))
    assert [p.value for p in serving.profiles] == ltr["profiles"]
    assert [k.value for k in serving.keys] == ltr["keys"]
    assert serving.max_embed_chars == ltr["max_embed_chars"]


def test_an_unknown_video_legs_field_is_rejected() -> None:
    doc = yaml.safe_load((REPO / "configs/search/profiles.yaml").read_text(encoding="utf-8"))
    doc["video_legs"]["surprise"] = 1
    with pytest.raises(ProfilesConfigError):
        parse_profiles_config(doc)


# ------------------------------------------------------------------------------ orchestrator
def test_scene_text_query_gets_both_legs_and_the_embedder_sees_the_text() -> None:
    backend = corpus(3)
    image = AlignedImageText()
    with make_orchestrator(backend, text_embedder=AlignedText(), image_embedder=image) as o:
        response = o.search(PLAIN)
    assert response.ranking_profile is RankingProfile.scene_discovery
    assert _keys(response.plan)[-2:] == [WRIST, THIRD]
    texts = [t for batch, _ in image.calls for t in batch]
    assert set(texts) == {PLAIN}  # the plan's lexical query (batched once for both cameras)
    assert all(role == "query" for _, role in image.calls)
    assert {WRIST, THIRD} <= set(response.context.query_vectors)
    assert {"ann_video_wrist:text_to_video_wrist", "ann_video_third:text_to_video_third"} <= {
        d.leg_id for d in response.legs
    }
    assert any(n.startswith("video_legs added") for n in response.notes)


def test_the_legs_follow_the_final_profile_override() -> None:
    with make_orchestrator(
        corpus(3), text_embedder=AlignedText(), image_embedder=AlignedImageText()
    ) as o:
        to_scene = o.search("force spike z 40 n then slip", profile="scene_discovery")
        away = o.search(PLAIN, profile="sim_config_match")
    assert {WRIST, THIRD} <= set(_keys(to_scene.plan))
    assert not {WRIST, THIRD} & set(_keys(away.plan))
    assert not any(n.startswith("video_legs") for n in away.notes)


def test_a_router_visual_cue_key_is_kept_and_the_other_is_added() -> None:
    query = "wrist camera view of a tilted metal cylinder"
    with make_orchestrator(corpus(2), text_embedder=AlignedText()) as o:
        routed = o.search(query)
    wrist = [v for v in routed.plan.vector_queries if v.key is WRIST]
    assert len(wrist) == 1 and _keys(routed.plan).count(THIRD) == 1


# ------------------------------------------------------------------------------ caller plans
def test_a_caller_plan_with_text_gets_both_legs_and_their_vectors() -> None:
    plan = ParsedSearchPlan(lexical_query="metal cylinder", ranking_profile=SCENE)
    backend = corpus(3)
    image = AlignedImageText()
    with make_orchestrator(backend, text_embedder=AlignedText(), image_embedder=image) as o:
        response = o.search(PLAIN, plan=plan)
    assert response.router is None
    assert _keys(response.plan) == [WRIST, THIRD]
    assert plan.vector_queries == ()  # the caller's object is not mutated
    assert response.plan == plan.model_copy(
        update={"vector_queries": response.plan.vector_queries}
    )  # nothing else of the plan changed
    assert {t for batch, _ in image.calls for t in batch} == {"metal cylinder"}
    assert {WRIST, THIRD} <= set(response.context.query_vectors)  # logged with the features
    assert {"ann_video_wrist:text_to_video_wrist", "ann_video_third:text_to_video_third"} <= {
        d.leg_id for d in response.legs if d.status == "ok"
    }
    assert any(n.startswith("video_legs added") for n in response.notes)


def test_a_caller_plan_without_a_lexical_query_embeds_the_cleaned_text() -> None:
    with make_orchestrator(corpus(2)) as o:
        response = o.search("  tilted\n cylinder ", plan=ParsedSearchPlan(ranking_profile=SCENE))
    assert [v.embed_text for v in response.plan.vector_queries] == ["tilted cylinder"] * 2


def test_a_routed_plan_passed_by_the_caller_equals_the_routed_query() -> None:
    backend = corpus(4)
    with make_orchestrator(
        backend, text_embedder=AlignedText(), image_embedder=AlignedImageText()
    ) as o:
        routed = o.search(PLAIN)
        given = o.search(PLAIN, plan=default_router().route(PLAIN))
    assert given.plan == routed.plan
    assert given.displayed_ids == routed.displayed_ids and given.scores == routed.scores
    assert set(given.context.query_vectors) == set(routed.context.query_vectors)
    for key, vector in routed.context.query_vectors.items():
        assert np.array_equal(given.context.query_vectors[key], vector)


def test_a_caller_plan_that_already_has_the_legs_is_unchanged() -> None:
    """The collection / evaluation path: they add the legs themselves, adding again is a no-op."""
    base = ParsedSearchPlan(lexical_query="metal cylinder", ranking_profile=SCENE)
    plan, _ = add_video_legs(base, PLAIN, load_profiles_config().video_legs)
    with make_orchestrator(
        corpus(3), text_embedder=AlignedText(), image_embedder=AlignedImageText()
    ) as o:
        response = o.search(PLAIN, plan=plan, profile=SCENE)
    assert response.plan == plan and _keys(response.plan) == [WRIST, THIRD]
    assert not any(n.startswith("video_legs") for n in response.notes)


def test_a_caller_key_is_never_replaced_or_duplicated() -> None:
    mine = VectorQuery(key=WRIST, embed_text="caller wording")
    plan = ParsedSearchPlan(lexical_query="x", vector_queries=(mine,), ranking_profile=SCENE)
    with make_orchestrator(corpus(2)) as o:
        response = o.search(PLAIN, plan=plan)
    assert response.plan.vector_queries[0] == mine
    assert _keys(response.plan) == [WRIST, THIRD]
    assert any(n == f"video_legs added: {[THIRD.value]}" for n in response.notes)


def test_caller_plan_legs_follow_the_final_profile() -> None:
    sim = ParsedSearchPlan(lexical_query="x", ranking_profile=RankingProfile.sim_config_match)
    scene = ParsedSearchPlan(lexical_query="x", ranking_profile=SCENE)
    with make_orchestrator(corpus(2)) as o:
        kept = o.search(PLAIN, plan=sim)
        to_scene = o.search(PLAIN, plan=sim, profile=SCENE)
        away = o.search(PLAIN, plan=scene, profile="sim_config_match")
    assert kept.plan.vector_queries == () == away.plan.vector_queries
    assert _keys(to_scene.plan) == [WRIST, THIRD]


@pytest.mark.parametrize("text", [None, "", "  \n "])
def test_a_caller_plan_without_text_is_unchanged(text: str | None) -> None:
    plan = ParsedSearchPlan(lexical_query="metal cylinder", ranking_profile=SCENE)
    with make_orchestrator(corpus(2)) as o:
        response = o.search(text, plan=plan)
    assert response.plan == plan and response.plan.vector_queries == ()
    assert not any(n.startswith("video_legs") for n in response.notes)


def test_the_cleaning_function_is_public_on_the_orchestrator_module() -> None:
    assert "clean_embed_text" in orchestrator_module.__all__
    assert orchestrator_module.clean_embed_text is clean_embed_text


def test_requests_without_text_are_unchanged() -> None:
    with make_orchestrator(corpus(2), text_embedder=AlignedText()) as o:
        wave = np.zeros((100, 16), dtype=np.float32).tolist()
        by_wave = o.search(waveform=wave)
        by_filter = o.search(filters=[]) if False else o.search(plan=ParsedSearchPlan())
    assert by_wave.plan.vector_queries == () == by_filter.plan.vector_queries


def test_example_paths_are_unchanged() -> None:
    example = doc(0, episode=0)
    backend = make_backend([example, *(doc(i, episode=i) for i in range(1, 4))])
    with make_orchestrator(
        backend, text_embedder=AlignedText(), image_embedder=AlignedImageText()
    ) as o:
        similar = o.similar_to_segment(example.segment_id)
        by_example = o.search_by_example(
            ExampleQuery(segment_id=example.segment_id, profile=RankingProfile.scene_discovery)
        )
    for response in (similar, by_example):
        assert response.plan.vector_queries == ()
        assert not {WRIST, THIRD} & set(response.context.query_vectors)
        assert not any(n.startswith("video_legs") for n in response.notes)
        assert not any("text_to_video" in r.leg_id for r in backend.requests)


def test_text_with_an_example_adds_text_legs_and_keeps_the_example_vectors() -> None:
    example = doc(0, episode=0)
    backend = make_backend([example, *(doc(i, episode=i) for i in range(1, 4))])
    with make_orchestrator(
        backend, text_embedder=AlignedText(), image_embedder=AlignedImageText()
    ) as o:
        plain = o.search(example_segment_id=example.segment_id)
        both = o.search(PLAIN, example_segment_id=example.segment_id)
    assert not {WRIST, THIRD} & set(plain.context.query_vectors)
    example_keys = {k for k in plain.context.query_vectors if k.value.startswith("example_")}
    for key in example_keys:  # the example-keyed vectors are bit-identical with and without text
        assert np.array_equal(both.context.query_vectors[key], plain.context.query_vectors[key])
    assert {WRIST, THIRD} <= set(both.context.query_vectors)
