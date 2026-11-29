"""Text-to-video query legs (backlog B-30): config, the plan rewrite, the shared planners."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr._collect.calls import plan_call, plan_text_query
from robosearch.ltr._collect.config import identity_sha256, load_collect_config
from robosearch.ltr._collect.video_legs import (
    VideoLegsConfig,
    VideoLegsConfigError,
    default_video_legs,
    load_video_legs_config,
    video_legs_applies,
    video_legs_sha256,
    with_video_legs,
)
from robosearch.ltr._labels.queries import EventPhrase, LabeledQuery, QueryIntent
from robosearch.schemas import ParsedSearchPlan, QueryVectorKey, RankingProfile, VectorQuery
from robosearch.search._orchestrator.config import VideoLegsConfig as ServingVideoLegs
from robosearch.search._orchestrator.video_legs import add_video_legs
from robosearch.search.orchestrator import clean_embed_text

from .test_collect_support import SIMILAR, FakeRouter

K = QueryVectorKey
P = RankingProfile
SEED = "01" + "0" * 24
SEG = f"{SEED}:event_phase:000"


def _cfg(**kw: object) -> VideoLegsConfig:
    args: dict[str, object] = {
        "enabled": True,
        "profiles": (P.scene_discovery,),
        "keys": (K.text_to_video_wrist, K.text_to_video_third),
        "max_embed_chars": 40,
    }
    args.update(kw)
    return VideoLegsConfig.model_validate(args)


def _plan(**kw: object) -> ParsedSearchPlan:
    return ParsedSearchPlan.model_validate({"ranking_profile": P.scene_discovery} | kw)


def _query(profile: P, kind: str, **kw: object) -> LabeledQuery:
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


def test_repository_config_is_active_for_scene_discovery_only() -> None:
    cfg = load_video_legs_config()
    assert cfg == default_video_legs() and default_video_legs() is default_video_legs()
    assert cfg.active and cfg.profiles == (P.scene_discovery,)
    assert set(cfg.keys) == {K.text_to_video_wrist, K.text_to_video_third}
    assert video_legs_applies(cfg, P.scene_discovery)
    for other in (P.sensor_anomaly_debug, P.training_data_mining, P.sim_config_match):
        assert not video_legs_applies(cfg, other)
    assert not video_legs_applies(None, P.scene_discovery)


def test_config_rejects_non_video_keys_duplicates_and_unknown_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="text_to_video"):
        _cfg(keys=(K.text_to_text_emb,))
    with pytest.raises(ValueError, match="duplicates"):
        _cfg(keys=(K.text_to_video_wrist, K.text_to_video_wrist))
    with pytest.raises(ValueError, match="duplicates"):
        _cfg(profiles=(P.scene_discovery, P.scene_discovery))
    bad = tmp_path / "video_legs.yaml"
    bad.write_text("version: 1\nenabled: true\nprofiles: []\nkeys: []\nmax_embed_chars: 5\nx: 1\n")
    with pytest.raises(VideoLegsConfigError):
        load_video_legs_config(bad)


def test_with_video_legs_uses_the_lexical_query_and_truncates() -> None:
    plan = with_video_legs(_plan(lexical_query="franka   cube  grasp"), "ignored text", _cfg())
    assert {v.key: v.embed_text for v in plan.vector_queries} == {
        K.text_to_video_wrist: "franka cube grasp",
        K.text_to_video_third: "franka cube grasp",
    }
    long = with_video_legs(_plan(), "a" * 100, _cfg())
    assert all(v.embed_text == "a" * 40 for v in long.vector_queries)
    assert [v.key for v in long.vector_queries] == [K.text_to_video_wrist, K.text_to_video_third]


def test_with_video_legs_is_idempotent_and_keeps_existing_keys() -> None:
    cfg = _cfg()
    once = with_video_legs(_plan(lexical_query="grasp"), "grasp", cfg)
    assert with_video_legs(once, "grasp", cfg) is once  # nothing left to add
    router_made = _plan(
        lexical_query="wrist grasp",
        vector_queries=(VectorQuery(key=K.text_to_video_wrist, embed_text="router text"),),
    )
    out = with_video_legs(router_made, "x", cfg)
    by_key = {v.key: v.embed_text for v in out.vector_queries}
    assert by_key == {K.text_to_video_wrist: "router text", K.text_to_video_third: "wrist grasp"}


def test_with_video_legs_is_a_no_op_when_off_or_nothing_to_embed() -> None:
    plan = _plan(lexical_query="grasp")
    assert with_video_legs(plan, "grasp", None) is plan
    assert with_video_legs(plan, "grasp", _cfg(enabled=False)) is plan
    assert with_video_legs(plan, "grasp", _cfg(profiles=(P.sim_config_match,))) is plan
    empty = _plan()
    assert with_video_legs(empty, None, _cfg()) is empty
    assert with_video_legs(empty, "  \n ", _cfg()) is empty


PARITY_TEXTS = (
    "franka   cube  grasp",
    "  padded\ttext\r\nover lines  ",
    "zero\u200bwidth\u2060joiner\ufeff",  # Cf: removed, not turned into a space
    "ctrl\x00chars\x1fand\x7fdel",  # Cc: a space
    "line\u2028and\u2029paragraph separators",
    "ideographic\u3000space and nbsp\u00a0here",
    "\u629a\u3092\u3064\u304b\u3080\u3000\u30ab\u30e1\u30e9",  # Japanese
    "a" * 39 + " tail beyond the limit",
    "\u200b" * 500 + "beyond the examined prefix",
    "x " * 400,
    "\u200b\x00 \n",  # nothing left to embed
    "",
)


@pytest.mark.parametrize("text", PARITY_TEXTS)
@pytest.mark.parametrize("via_lexical", [False, True])
def test_collection_embeds_the_same_text_as_the_orchestrator(text: str, via_lexical: bool) -> None:
    """Training-serving parity of the leg text (invariant 6): one cleaning function."""
    ltr_cfg = _cfg()
    serving_cfg = ServingVideoLegs(
        enabled=True,
        profiles=ltr_cfg.profiles,
        keys=ltr_cfg.keys,
        max_embed_chars=ltr_cfg.max_embed_chars,
    )
    plan = _plan(lexical_query=text) if via_lexical and text else _plan()
    request = "unused request text" if via_lexical and text else text
    collected = with_video_legs(plan, request, ltr_cfg)
    served, _ = add_video_legs(plan, request, serving_cfg)
    assert [(v.key, v.embed_text) for v in collected.vector_queries] == [
        (v.key, v.embed_text) for v in served.vector_queries
    ]
    expected = clean_embed_text(text, ltr_cfg.max_embed_chars)
    assert [v.embed_text for v in collected.vector_queries] == ([expected] * 2 if expected else [])


def test_format_characters_never_reach_the_embedder() -> None:
    plan = with_video_legs(_plan(), "gra\u200bsp\x00cube", _cfg())
    assert {v.embed_text for v in plan.vector_queries} == {"grasp cube"}


def test_plan_text_query_applies_to_scene_discovery_only() -> None:
    router = FakeRouter()
    plan = plan_text_query(router, "grasp the cube", P.scene_discovery)
    assert plan is not None and plan.ranking_profile is P.scene_discovery
    assert {v.key for v in plan.vector_queries} == {K.text_to_video_wrist, K.text_to_video_third}
    assert plan_text_query(router, "grasp the cube", P.training_data_mining) is None
    assert plan_text_query(router, "grasp the cube", P.scene_discovery, None) is None


def test_structured_scene_query_gets_the_legs_too_and_others_do_not() -> None:
    phrase = EventPhrase(tokens=("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"), max_gap=1, ordered=True)
    q = _query(P.scene_discovery, "event", text="force spike then slip", event_query=phrase)
    call = plan_call(q, router=FakeRouter(), similar=SIMILAR, waveform_maker=None)
    assert call.route == "structured" and call.plan is not None
    assert {v.key for v in call.plan.vector_queries} == {
        K.text_to_video_wrist,
        K.text_to_video_third,
    }
    assert "text_to_video legs added" in call.notes
    other = _query(P.sensor_anomaly_debug, "event", text="force spike", event_query=phrase)
    call2 = plan_call(other, router=FakeRouter(), similar=SIMILAR, waveform_maker=None)
    assert call2.plan is not None and call2.plan.vector_queries == ()


def test_identity_changes_only_with_an_active_video_legs_sha() -> None:
    collect = load_collect_config()
    base = identity_sha256(collect)
    assert identity_sha256(collect, None) == base  # earlier runs keep their identity
    sha = video_legs_sha256(_cfg())
    assert identity_sha256(collect, sha) != base
    assert identity_sha256(collect, sha) == identity_sha256(collect, sha)
    assert video_legs_sha256(_cfg(max_embed_chars=41)) != sha
