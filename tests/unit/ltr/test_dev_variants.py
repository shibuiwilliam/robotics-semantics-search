"""The Japanese-baseline candidates C0, J1 to J3 as configuration objects (ADR-0019 D-5)."""

from __future__ import annotations

from typing import Any

import pytest

from robosearch.ltr._dev.variants import (
    ALL_VARIANTS,
    VARIANTS,
    profiles_config_for,
    router_config_for,
    variant_digest,
)
from robosearch.schemas import QueryVectorKey, RecallChannel
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search._router.config import load_router_config
from robosearch.search.query_router import QueryRouter

pytestmark = pytest.mark.unit
ROUTER = load_router_config()
PROFILES = load_profiles_config()


def _without(dump: dict[str, Any], key: str) -> dict[str, Any]:
    return {k: v for k, v in dump.items() if k != key}


def test_the_candidate_set_and_order() -> None:
    assert ALL_VARIANTS == ("C0", "J1", "J2", "J3")
    assert set(VARIANTS) == set(ALL_VARIANTS)


def test_c0_is_the_committed_configuration_unchanged() -> None:
    v = VARIANTS["C0"]
    assert router_config_for(ROUTER, v) == ROUTER
    assert profiles_config_for(PROFILES, v) == PROFILES


@pytest.mark.parametrize(("vid", "mode"), [("J1", "original"), ("J2", "lexical_or_original")])
def test_j1_and_j2_change_only_the_router_switch(vid: str, mode: str) -> None:
    v = VARIANTS[vid]
    cfg = router_config_for(ROUTER, v)
    assert cfg.cjk_embed_text == mode
    assert _without(cfg.model_dump(mode="json"), "cjk_embed_text") == _without(
        ROUTER.model_dump(mode="json"), "cjk_embed_text"
    )
    assert profiles_config_for(PROFILES, v) == PROFILES


def test_j3_halves_the_ann_text_weight_for_japanese_text_on_every_profile_only() -> None:
    v = VARIANTS["J3"]
    assert router_config_for(ROUTER, v) == ROUTER
    scratch = profiles_config_for(PROFILES, v)
    assert set(scratch.profiles) == set(PROFILES.profiles)
    for profile, settings in scratch.profiles.items():
        assert settings.cjk_rrf_weights[RecallChannel.ann_text] == 0.5
        assert settings.model_copy(update={"cjk_rrf_weights": {}}) == PROFILES.profiles[
            profile
        ].model_copy(update={"cjk_rrf_weights": {}})
        english = "a franka lifts a heavy box"
        assert settings.weights_for_text(english) == PROFILES.profiles[profile].weights_for_text(
            english
        )  # non-Japanese text is never affected
        assert settings.weights_for_text("把持して落とした")[RecallChannel.ann_text] == 0.5


def test_the_committed_configuration_objects_are_never_modified() -> None:
    before_r, before_p = ROUTER.model_dump(mode="json"), PROFILES.model_dump(mode="json")
    for v in VARIANTS.values():
        router_config_for(ROUTER, v)
        profiles_config_for(PROFILES, v)
    assert ROUTER.model_dump(mode="json") == before_r
    assert PROFILES.model_dump(mode="json") == before_p


def test_digests_are_stable_and_distinct() -> None:
    digests = {
        vid: variant_digest(v, router_config_for(ROUTER, v), profiles_config_for(PROFILES, v))
        for vid, v in VARIANTS.items()
    }
    assert len(set(digests.values())) == 4
    again = variant_digest(
        VARIANTS["J1"],
        router_config_for(ROUTER, VARIANTS["J1"]),
        profiles_config_for(PROFILES, VARIANTS["J1"]),
    )
    assert again == digests["J1"] and len(again) == 64


def test_a_scratch_router_embeds_what_the_candidate_says_for_japanese_only() -> None:
    glossary = QueryRouter().glossary
    ja, en = "力覚スパイクのあとに滑った把持", "a franka lifts a heavy box slowly"

    def embed(vid: str, text: str) -> str:
        router = QueryRouter(router_config_for(ROUTER, VARIANTS[vid]), glossary)
        plan = router.route(text)
        (vec,) = [v for v in plan.vector_queries if v.key is QueryVectorKey.text_to_text_emb]
        assert vec.embed_text is not None
        return vec.embed_text

    c0, j1 = embed("C0", ja), embed("J1", ja)
    assert j1.startswith(c0.split(" (")[0])  # J1: the cleaned original only
    assert "(" not in j1
    for vid in ("J1", "J2"):
        assert embed(vid, en) == embed("C0", en)  # non-CJK text is never affected
