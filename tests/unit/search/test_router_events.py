"""Event phrases: order, direction (EN vs JA), proximity and chains."""

from __future__ import annotations

import pytest

from robosearch.search.query_router import QueryRouter


def _event(router: QueryRouter, text: str) -> tuple[list[str], bool, int]:
    query = router.route(text).event_query
    assert query is not None, text
    return [t.value for t in query.tokens], query.ordered, query.max_gap


SPIKE, SLIP, DROP = "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("force spike then slip", ([SPIKE, SLIP], True, 5)),
        ("force spike followed by slip", ([SPIKE, SLIP], True, 5)),
        ("slip after a force spike", ([SPIKE, SLIP], True, 5)),
        ("slip following a force spike", ([SPIKE, SLIP], True, 5)),
        ("slip right after a force spike", ([SPIKE, SLIP], True, 2)),
        ("slip immediately after force spike", ([SPIKE, SLIP], True, 2)),
        ("force spike right before slip", ([SPIKE, SLIP], True, 2)),
        ("force spike before slip", ([SPIKE, SLIP], True, 5)),
        ("slip preceded by a force spike", ([SPIKE, SLIP], True, 5)),
        ("force spike → slip", ([SPIKE, SLIP], True, 5)),
        ("force spike and slip at the same time", ([SPIKE, SLIP], False, 3)),
        ("force spike then slip within 4 events", ([SPIKE, SLIP], True, 4)),
        ("force spike then slip within 99999 events", ([SPIKE, SLIP], True, 50)),
        ("力覚スパイク直後に滑った", ([SPIKE, SLIP], True, 2)),
        ("滑った直後に力覚スパイクがあった", ([SLIP, SPIKE], True, 2)),
        ("力覚スパイクの後に滑った", ([SPIKE, SLIP], True, 5)),
        ("滑ったあとに力覚スパイク", ([SLIP, SPIKE], True, 5)),
        ("力覚スパイクの前に滑った", ([SLIP, SPIKE], True, 5)),
        ("力覚スパイクと滑りが同時に", ([SPIKE, SLIP], False, 3)),
        ("力覚スパイクのあと二イベント以内に滑った", ([SPIKE, SLIP], True, 2)),
        ("force spike, then slip, then drop", ([SPIKE, SLIP, DROP], True, 5)),
        ("drop after slip after force spike", ([SPIKE, SLIP, DROP], True, 5)),
    ],
)
def test_event_phrases(
    router: QueryRouter, text: str, expected: tuple[list[str], bool, int]
) -> None:
    assert _event(router, text) == expected


def test_x_and_y_force_spikes_are_distinguished(router: QueryRouter) -> None:
    assert _event(router, "x force spike then slip")[0] == ["FORCE_SPIKE_X", SLIP]
    assert _event(router, "y-axis force spike")[0] == ["FORCE_SPIKE_Y"]


def test_mixed_direction_chain_is_unordered_with_a_note(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("slip after force spike then drop")
    assert "mixed_event_direction" in diag.codes()
    assert plan.event_query is not None and plan.event_query.ordered is False


def test_failure_word_inside_a_sequence_does_not_filter(router: QueryRouter) -> None:
    plan = router.route("slip right after a force spike")
    assert not plan.hard_filters  # "slip" is an event here, not a failure-mode filter
    plan = router.route("slip")
    assert {f.field for f in plan.hard_filters} == {"params.failure_mode", "params.task_success"}


def test_force_spike_adds_a_soft_boost_unless_a_force_bound_is_given(router: QueryRouter) -> None:
    plan = router.route("force spike then slip")
    assert [b.filter.field for b in plan.soft_boosts] == ["sensor_stats.peak_contact_force_n"]
    plan = router.route("force spike above 60 N then slip")
    assert not plan.soft_boosts
    assert plan.hard_filters[0].field == "sensor_stats.peak_contact_force_n"


def test_lexical_query_uses_english_event_words_for_japanese(router: QueryRouter) -> None:
    assert router.route("力覚スパイク直後に滑った").lexical_query == "force spike slip"


def test_profiles_follow_intent_cues(router: QueryRouter) -> None:
    assert router.route("force spike then slip").ranking_profile.value == "sensor_anomaly_debug"
    assert (
        router.route("diverse clean episodes for imitation learning").ranking_profile.value
        == "training_data_mining"
    )
    assert (
        router.route("same parameters as friction 0.5").ranking_profile.value == "sim_config_match"
    )
    assert router.route("a red box on the table").ranking_profile.value == "scene_discovery"
    assert router.route("手首カメラの映像").ranking_profile.value == "scene_discovery"
    assert router.route("oscillation in the arm").ranking_profile.value == "sensor_anomaly_debug"


def test_vector_queries_follow_the_viewpoint_words(router: QueryRouter) -> None:
    def keys(text: str) -> list[str]:
        return sorted(v.key.value for v in router.route(text).vector_queries)

    assert keys("wrist camera footage of a cube") == ["text_to_text_emb", "text_to_video_wrist"]
    assert keys("third person view of a cube") == ["text_to_text_emb", "text_to_video_third"]
    assert keys("video of a cube") == [
        "text_to_text_emb",
        "text_to_video_third",
        "text_to_video_wrist",
    ]
    assert keys("friction below 0.3") == []
    assert keys("force spike then slip") == []


def test_japanese_embed_text_keeps_the_query_and_adds_english_terms(router: QueryRouter) -> None:
    plan = router.route("傾いた金属の円柱")
    (vector,) = plan.vector_queries
    assert vector.embed_text == "傾いた金属の円柱 (tilted metal cylinder)"
    assert plan.lexical_query == "tilted metal cylinder"


def test_sudachi_tokenizes_unknown_japanese_words(router: QueryRouter) -> None:
    plan = router.route("ゆっくり回転するロボット")
    terms = (plan.lexical_query or "").split()
    assert "slow" in terms  # glossary expansion of ゆっくり
    assert "回転" in terms  # unknown noun kept as a sudachi token (SplitMode.B)
