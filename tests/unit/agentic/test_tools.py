"""The four read-only tools and the leakage rules 2, 3 and 4 of ADR-0023 A-21."""

from __future__ import annotations

import re
from typing import Any

import pytest

from robosearch.agentic.base import AgentRunState, AgentToolbox
from robosearch.agentic.config import AgentConfig, load_agent_config
from robosearch.agentic.tools import (
    FACT_FIELDS,
    ROW_FIELDS,
    EmptyToolbox,
    ExclusionSet,
    RoboSearchToolbox,
    ToolLimits,
    estimate_tokens,
)
from robosearch.providers.base import ERToolCall
from tests.unit.agentic._fakes import (
    EPISODE_IDS,
    FakeCatalog,
    FakeSearcher,
    make_episode,
    make_segment_doc,
)
from tests.unit.schemas._examples import segment_data

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def config() -> AgentConfig:
    return load_agent_config()


def _box(
    config: AgentConfig,
    *,
    n: int = 3,
    exclusion: ExclusionSet | None = None,
    caption: str | None = None,
    episodes: int | None = None,
) -> tuple[RoboSearchToolbox, FakeSearcher, FakeCatalog]:
    segments = [make_segment_doc(i, task_success=False) for i in range(n)]
    if caption is not None:
        segments = [s.model_copy(update={"auto_caption_en": caption}) for s in segments]
    eps = [make_episode(i, success=False, mode="slip") for i in range(episodes or n)]
    searcher, catalog = FakeSearcher(segments), FakeCatalog(eps)
    toolbox = RoboSearchToolbox(
        searcher=searcher,
        catalog=catalog,
        declarations=config.search_declarations(),
        limits=ToolLimits(),
        exclusion=exclusion or ExclusionSet(),
    )
    return toolbox, searcher, catalog


def _call(name: str, args: dict[str, Any], k: int = 0) -> ERToolCall:
    return ERToolCall(call_id=f"c{k}", name=name, arguments=args)


def _row_keys(text: str) -> list[list[str]]:
    rows = [line for line in text.splitlines() if re.match(r"^\d+\) ", line)]
    return [[kv.split("=", 1)[0] for kv in row.split(") ", 1)[1].split(" | ")] for row in rows]


def test_the_toolbox_satisfies_the_protocol_and_arm_n_has_no_tools(config: AgentConfig) -> None:
    box, _, _ = _box(config)
    assert isinstance(box, AgentToolbox) and isinstance(EmptyToolbox(), AgentToolbox)
    assert EmptyToolbox().declarations == ()
    assert [d.name for d in box.declarations] == [
        "search_past_cases",
        "similar_to_current",
        "outcome_stats",
        "get_episode_facts",
    ]
    result = EmptyToolbox().execute(_call("outcome_stats", {}), AgentRunState(task_id="x"))
    assert result.is_error


def test_rows_hold_only_the_whitelisted_fields(config: AgentConfig) -> None:
    box, _, _ = _box(config)
    state = AgentRunState(task_id="x")
    result = box.execute(_call("search_past_cases", {"outcome": "slip", "top_k": 3}), state)
    assert not result.is_error
    keys = _row_keys(result.text)
    assert len(keys) == 3 and all(k == list(ROW_FIELDS) for k in keys)
    lowered = result.text.lower()
    for forbidden in ("file://", "uri", "zarr", ".mp4", "/users/", "sax_tokens", "vectors"):
        assert forbidden not in lowered
    assert state.tool_calls_used == 1


def test_rows_report_scene_outcome_knobs_and_the_template_caption(config: AgentConfig) -> None:
    box, _, _ = _box(config)
    text = box.execute(
        _call("search_past_cases", {"task_type": "pick_and_place"}), AgentRunState(task_id="x")
    ).text
    first = text.splitlines()[1]
    assert "case_id=" + f"{EPISODE_IDS[0]}:sliding_2s:0000" in first
    assert "episode_id=" + EPISODE_IDS[0] in first
    for fragment in (
        "scenario=pick_and_place",
        "shape=box",
        "material=plastic",
        "style=nominal",
        "outcome=failure",
        "failure_mode=slip",
        "grasp_strength=0.8",
        "mass_kg=0.35",
        "friction=0.8",
        "events=CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP",
    ):
        assert fragment in first, fragment


def test_a_result_is_at_most_600_tokens_even_with_long_captions(config: AgentConfig) -> None:
    long_caption = " ".join(f"word{i}" for i in range(400))
    box, _, _ = _box(config, n=5, caption=long_caption)
    result = box.execute(
        _call("search_past_cases", {"outcome": "slip", "top_k": 5}), AgentRunState(task_id="x")
    )
    assert estimate_tokens(result.text) <= 600
    assert "word39" in result.text and "word40 " not in result.text  # 40 words, then cut
    for row in _row_keys(result.text):
        assert row == list(ROW_FIELDS)


def test_the_search_plan_is_built_directly_and_uses_the_presets(config: AgentConfig) -> None:
    box, searcher, _ = _box(config)
    state = AgentRunState(task_id="x")
    box.execute(_call("search_past_cases", {"outcome": "slip", "object_shape": "box"}), state)
    call = searcher.search_calls[-1]
    assert call["usecase"].name == "qa_failure_triage" and call["text"] is None
    fields = {(f.field, f.eq) for f in call["plan"].hard_filters}
    assert fields == {("params.failure_mode", "slip"), ("mjcf_entities", "object_box")}
    assert call["shaping"].max_per_episode == 1
    box.execute(_call("search_past_cases", {"text": "lift", "outcome": "success"}), state)
    call = searcher.search_calls[-1]
    assert call["usecase"].name == "device_recall"
    assert call["plan"].lexical_query == "lift"
    assert [(f.field, f.eq) for f in call["plan"].hard_filters] == [("params.task_success", True)]


def test_search_needs_some_criterion_and_reports_an_empty_result(config: AgentConfig) -> None:
    box, searcher, _ = _box(config)
    result = box.execute(_call("search_past_cases", {}), AgentRunState(task_id="x"))
    assert result.is_error and "free text or at least one facet" in result.text
    assert not searcher.search_calls
    empty = RoboSearchToolbox(
        searcher=FakeSearcher([]),
        catalog=FakeCatalog([]),
        declarations=config.search_declarations(),
    )
    ok = empty.execute(_call("search_past_cases", {"outcome": "drop"}), AgentRunState(task_id="x"))
    assert not ok.is_error and ok.text == "No matching cases."


def test_closed_references_for_similar_to_current(config: AgentConfig) -> None:
    box, searcher, _ = _box(config)
    state = AgentRunState(task_id="x")
    case_id = f"{EPISODE_IDS[0]}:sliding_2s:0000"
    refused = box.execute(_call("similar_to_current", {"reference": case_id}), state)
    assert refused.is_error and "earlier tool result" in refused.text
    assert not searcher.similar_calls
    found = box.execute(_call("search_past_cases", {"outcome": "slip"}), state)
    assert case_id in state.returned_ids and EPISODE_IDS[0] in state.returned_ids
    del found
    other = f"{EPISODE_IDS[9]}:sliding_2s:0000"  # a real-looking id the run never saw
    assert box.execute(_call("similar_to_current", {"reference": other}), state).is_error
    ok = box.execute(
        _call(
            "similar_to_current",
            {"reference": case_id, "vary": ["robot_model"], "outcome": "opposite"},
        ),
        state,
    )
    assert not ok.is_error
    sent = searcher.similar_calls[-1]
    assert sent["segment_id"] == case_id and sent["usecase"].name == "device_recall"
    assert [a.value for a in sent["variation"].vary] == ["robot_model"]
    assert sent["variation"].outcome.value == "opposite"
    assert _row_keys(ok.text)[0] == list(ROW_FIELDS)
    assert state.tool_calls_used == 4  # an erroring call counts too


def test_closed_references_for_get_episode_facts(config: AgentConfig) -> None:
    box, _, _ = _box(config)
    state = AgentRunState(task_id="x")
    refused = box.execute(_call("get_episode_facts", {"episode_id": EPISODE_IDS[1]}), state)
    assert refused.is_error and "earlier tool result" in refused.text
    box.execute(_call("search_past_cases", {"outcome": "slip"}), state)
    ok = box.execute(_call("get_episode_facts", {"episode_id": EPISODE_IDS[1]}), state)
    assert not ok.is_error
    keys = [kv.split("=", 1)[0] for kv in ok.text.splitlines()[1].split(" | ")]
    assert keys == list(FACT_FIELDS)
    assert "duration_sec=8" in ok.text and "failure_mode=slip" in ok.text


def test_event_tokens_of_an_episode_come_from_its_segments_in_time_order(
    config: AgentConfig,
) -> None:
    early = make_segment_doc(0).model_copy(update={"event_sequence_tokens": "CONTACT_START"})
    data = segment_data()
    data.update(
        segment_id=f"{EPISODE_IDS[0]}:sliding_2s:0001",
        episode_id=EPISODE_IDS[0],
        start_sec=4.0,
        end_sec=6.0,
        event_sequence_tokens="CONTACT_START TANGENTIAL_SLIP",
    )
    from robosearch.schemas import SegmentDocument

    late = SegmentDocument.model_validate(data)
    box = RoboSearchToolbox(
        searcher=FakeSearcher([]),
        catalog=FakeCatalog([make_episode(0)], [late, early]),
        declarations=config.search_declarations(),
    )
    state = AgentRunState(task_id="x", returned_ids={EPISODE_IDS[0]})
    text = box.execute(_call("get_episode_facts", {"episode_id": EPISODE_IDS[0]}), state).text
    assert "events=CONTACT_START TANGENTIAL_SLIP" in text  # consecutive duplicates collapse


def test_the_exclusion_set_hides_episodes_and_digests(config: AgentConfig) -> None:
    box, _, _ = _box(config, exclusion=ExclusionSet(episode_ids=frozenset({EPISODE_IDS[1]})))
    state = AgentRunState(task_id="x")
    text = box.execute(_call("search_past_cases", {"outcome": "slip"}), state).text
    assert EPISODE_IDS[1] not in text and EPISODE_IDS[0] in text
    assert EPISODE_IDS[1] not in state.returned_ids  # and it cannot be referenced later
    state.returned_ids.add(EPISODE_IDS[1])
    assert box.execute(_call("get_episode_facts", {"episode_id": EPISODE_IDS[1]}), state).is_error
    marked = make_episode(2, success=False, mode="slip", params_sha256="ab" * 32)
    searcher = FakeSearcher([make_segment_doc(2, task_success=False)])
    by_digest = RoboSearchToolbox(
        searcher=searcher,
        catalog=FakeCatalog([marked]),
        declarations=config.search_declarations(),
        exclusion=ExclusionSet(params_sha256s=frozenset({"ab" * 32})),
    )
    result = by_digest.execute(
        _call("search_past_cases", {"outcome": "slip"}), AgentRunState(task_id="x")
    )
    assert result.text == "No matching cases."


def test_outcome_stats_hand_computed_and_too_few_cases(config: AgentConfig) -> None:
    episodes = [make_episode(i, success=i < 4, mode="slip" if i % 2 else "drop") for i in range(8)]
    episodes += [make_episode(8, success=True, material_class="metal")]
    box = RoboSearchToolbox(
        searcher=FakeSearcher([]),
        catalog=FakeCatalog(episodes),
        declarations=config.search_declarations(),
    )
    state = AgentRunState(task_id="x")
    text = box.execute(_call("outcome_stats", {"object_shape": "box"}), state).text
    # 9 cases, 5 successes (indices 0-3 and 8), failures 4: i=4 drop, 5 slip, 6 drop, 7 slip
    assert "n=9" in text and "success_rate=0.56" in text
    assert "failure_modes: drop=0.22, slip=0.22" in text
    assert "success_knob_means: grasp_strength=0.82" in text  # mean(0.80..0.83, 0.88)
    metal = box.execute(_call("outcome_stats", {"material_class": "metal"}), state)
    assert metal.text == "too few cases" and not metal.is_error
    none = box.execute(_call("outcome_stats", {"task_type": "stack"}), state)
    assert none.text == "too few cases"
    assert _row_keys(text) == []  # no ids are returned by outcome_stats
    assert not state.returned_ids


def test_outcome_stats_hides_knob_means_when_there_are_too_few_successes(
    config: AgentConfig,
) -> None:
    episodes = [make_episode(i, success=i < 2, mode="slip") for i in range(6)]
    box = RoboSearchToolbox(
        searcher=FakeSearcher([]),
        catalog=FakeCatalog(episodes),
        declarations=config.search_declarations(),
    )
    text = box.execute(_call("outcome_stats", {}), AgentRunState(task_id="x")).text
    assert "n=6" in text and "success_knob_means: too few successes" in text


def test_a_bad_argument_is_an_error_result_not_an_exception(config: AgentConfig) -> None:
    box, _, _ = _box(config)
    state = AgentRunState(task_id="x")
    bad = box.execute(_call("search_past_cases", {"top_k": 99}), state)
    assert bad.is_error and bad.text.startswith("Error: invalid arguments")
    unknown = box.execute(_call("drop_database", {}), state)
    assert unknown.is_error and "unknown tool" in unknown.text
    assert state.tool_calls_used == 2


def test_top_k_is_capped_at_five(config: AgentConfig) -> None:
    box, searcher, _ = _box(config, n=8, episodes=8)
    text = box.execute(
        _call("search_past_cases", {"outcome": "slip", "top_k": 5}), AgentRunState(task_id="x")
    ).text
    assert len(_row_keys(text)) <= 5
    assert searcher.search_calls[-1]["top_k"] <= 10


def test_declarations_must_be_exactly_the_four_tools(config: AgentConfig) -> None:
    with pytest.raises(ValueError, match="exactly the four tools"):
        RoboSearchToolbox(
            searcher=FakeSearcher([]),
            catalog=FakeCatalog([]),
            declarations=config.action_declarations(),
        )
