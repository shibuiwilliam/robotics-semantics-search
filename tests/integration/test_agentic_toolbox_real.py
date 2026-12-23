"""The four agent tools against the REAL search stack (ADR-0023 A-21, task P7-E2c).

The corpus is ``bench-diverse-tiny`` built with the production ``build_corpus`` (Pass 1 + Pass 2,
30 episodes, 3 rendered) into a temporary data dir, annotated and indexed with MOCK embedders into
the real ``LocalIndexBackend`` (no model is loaded or downloaded). The tools run through
``agentic.wiring.open_corpus_tools``: a real ``SearchOrchestrator`` (no embedders, RRF only), the
real catalog for the episode rows and the real index for ``segments_of``. Checked:

* every search result row carries exactly the whitelisted fields in the fixed order, one row per
  episode, no URI or path, and every result is within the 600 token cap;
* closed references: ``similar_to_current`` and ``get_episode_facts`` accept only an id that an
  earlier result of the same run returned (a real, unreturned segment id is refused);
* the exclusion set hides an episode from search results, similar results and facts;
* ``get_episode_facts`` reads the ordered event tokens through the index-backed ``segments_of``;
* ``outcome_stats`` answers "too few cases" below the minimum group size and a rate above it;
* the fresh-scene digests of the corpus are read from the real ground truth files.

Markers: ``integration`` + ``sim`` + ``models`` (the repository's markers for tests that build a
corpus; this one loads NO model but renders for about a minute), so it is deselected by default.
It NEEDS THE HEAVY LOCK (Pass 2 renders)::

    uv run --no-sync python scripts/heavy_lock.py --label p7-e2c -- env OMP_NUM_THREADS=1 \\
        ROBOSEARCH_WORKERS=2 uv run --no-sync pytest -q -s -p no:cacheprovider \\
        -m "integration and sim" tests/integration/test_agentic_toolbox_real.py
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Final

import pytest

from robosearch.agentic.base import AgentRunState
from robosearch.agentic.config import AgentConfig, load_agent_config
from robosearch.agentic.tools import (
    FACT_FIELDS,
    ROW_FIELDS,
    ExclusionSet,
    RoboSearchToolbox,
    ToolLimits,
    estimate_tokens,
)
from robosearch.agentic.wiring import CorpusTools, corpus_scene_digests, open_corpus_tools
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import index_run
from robosearch.providers.base import ERToolCall, ERToolResult
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.sim.attempt import AttemptScene
from tests.sim_smoke.test_diverse_tiny import CORPUS, N_EPISODES, DiverseTiny, build_diverse_tiny
from tests.unit.agentic._fakes import make_task

pytestmark = [
    pytest.mark.integration,
    pytest.mark.sim,
    pytest.mark.models,
    pytest.mark.timeout(900),
]

INDEX: Final[str] = CORPUS
TOKEN_CAP: Final[int] = 600


@dataclass(frozen=True)
class Stack:
    tiny: DiverseTiny
    config: AgentConfig
    tools: CorpusTools

    def call(self, state: AgentRunState, name: str, **arguments: Any) -> ERToolResult:
        toolbox = self.tools.toolbox_for(make_task(), "t")
        counter = len(state.returned_ids) + state.tool_calls_used
        call = ERToolCall(call_id=f"c{counter}", name=name, arguments=arguments)
        result = toolbox.execute(call, state)
        assert result.name == name and result.call_id == call.call_id
        assert estimate_tokens(result.text) <= TOKEN_CAP, (name, len(result.text))
        return result


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    tiny = build_diverse_tiny(tmp_path_factory.mktemp("agentic_toolbox_real"))
    settings = tiny.settings
    annotate_run(CORPUS, settings=settings)
    index_run(
        CORPUS,
        index_name=INDEX,
        settings=settings,
        providers={
            "text_embed": MockTextEmbedder(48),
            "ts_embed": MockTSEmbedder(80),
            "video_embed": MockImageTextEmbedder(64),
        },
    )
    base = load_agent_config()
    config = base.model_copy(
        update={"tools": base.tools.model_copy(update={"corpus_run_id": CORPUS})}
    )
    tools = open_corpus_tools(lake=tiny.paths, index_path=settings.index_dir / INDEX, config=config)
    try:
        yield Stack(tiny, config, tools)
    finally:
        tools.close()


def _fields(row: str) -> list[str]:
    return [part.split("=", 1)[0].strip() for part in row.split(" | ")]


_ROW_LINE: Final[re.Pattern[str]] = re.compile(r"^\d+\) (.*)$")


def _rows(text: str) -> list[str]:
    return [m.group(1) for line in text.splitlines() if (m := _ROW_LINE.match(line))]


def _value(row: str, field: str) -> str:
    for part in row.split(" | "):
        key, _, value = part.partition("=")
        if key.strip() == field:
            return value.strip()
    raise AssertionError(field)


def test_search_rows_are_whitelisted_one_per_episode_and_within_the_cap(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    result = stack.call(state, "search_past_cases", task_type="pick_and_place", top_k=5)
    assert not result.is_error, result.text
    rows = _rows(result.text)
    assert rows, result.text
    assert len(rows) <= 5
    for row in rows:
        assert tuple(_fields(row)) == ROW_FIELDS
        assert "file:" not in row and "://" not in row and ".zarr" not in row and ".mp4" not in row
        assert _value(row, "scenario") == "pick_and_place"
    episodes = [_value(r, "episode_id") for r in rows]
    assert len(set(episodes)) == len(episodes)  # one result per episode
    # every returned id became a legal reference
    returned = {_value(r, "case_id") for r in rows} | set(episodes)
    assert returned <= state.returned_ids
    assert state.tool_calls_used == 1


def test_a_broad_search_still_fits_the_token_cap(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    for facets in ({"text": "robot grasp lift"}, {"robot_model": "franka_panda"}):
        result = stack.call(state, "search_past_cases", top_k=5, **facets)
        assert not result.is_error, result.text
    assert state.tool_calls_used == 2


def test_references_are_closed_over_the_ids_of_this_run(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    # a real segment id that no result of this run returned
    docs = stack.tools.catalog.segments_of(stack.tiny.records[0].episode_id)
    assert docs
    unreturned = docs[0].segment_id
    refused = stack.call(state, "similar_to_current", reference=unreturned)
    assert refused.is_error and "returned" in refused.text
    refused_facts = stack.call(
        state, "get_episode_facts", episode_id=stack.tiny.records[0].episode_id
    )
    assert refused_facts.is_error and "returned" in refused_facts.text

    found = stack.call(state, "search_past_cases", task_type="pick_and_place", top_k=3)
    first = _rows(found.text)[0]
    similar = stack.call(state, "similar_to_current", reference=_value(first, "case_id"), top_k=3)
    assert not similar.is_error, similar.text
    for row in _rows(similar.text):
        assert tuple(_fields(row)) == ROW_FIELDS
        assert _value(row, "episode_id") != _value(first, "episode_id")  # never the seed's episode
    assert {_value(r, "case_id") for r in _rows(similar.text)} <= state.returned_ids


def test_episode_facts_carry_the_ordered_events_from_the_index(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    seen_events = False
    for scenario in ("pick_and_place", "bin_place", "stack", "push_slide"):
        found = stack.call(state, "search_past_cases", task_type=scenario, top_k=3)
        for row in _rows(found.text):
            episode_id = _value(row, "episode_id")
            facts = stack.call(state, "get_episode_facts", episode_id=episode_id)
            assert not facts.is_error, facts.text
            (line,) = _rows(facts.text.replace("Episode facts:\n", "1) ")) or [""]
            assert tuple(_fields(line)) == FACT_FIELDS
            assert _value(line, "episode_id") == episode_id
            events = _value(line, "events")
            assert events not in ("n/a",), line
            seen_events = seen_events or events != "none"
    assert seen_events, "no episode of the tiny corpus returned event tokens"


def test_the_exclusion_set_hides_an_episode_everywhere(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    probe = stack.call(state, "search_past_cases", task_type="pick_and_place", top_k=5)
    rows = _rows(probe.text)
    hidden_episode = _value(rows[0], "episode_id")
    hidden_case = _value(rows[0], "case_id")
    toolbox = RoboSearchToolbox(
        searcher=stack.tools.orchestrator,
        catalog=stack.tools.catalog,
        declarations=stack.config.search_declarations(),
        limits=ToolLimits(corpus_run_id=CORPUS),
        exclusion=ExclusionSet(episode_ids=frozenset({hidden_episode})),
    )
    fresh = AgentRunState(task_id="t001")
    fresh.returned_ids.update((hidden_episode, hidden_case))  # even a legal reference is refused

    def run(name: str, **arguments: Any) -> ERToolResult:
        return toolbox.execute(ERToolCall(call_id="x", name=name, arguments=arguments), fresh)

    searched = run("search_past_cases", task_type="pick_and_place", top_k=5)
    assert hidden_episode not in searched.text
    similar = run("similar_to_current", reference=hidden_case, top_k=5)
    assert hidden_episode not in similar.text
    facts = run("get_episode_facts", episode_id=hidden_episode)
    assert facts.is_error and hidden_episode not in facts.text.replace("no such episode", "")


def test_outcome_stats_has_a_minimum_group_size(stack: Stack) -> None:
    state = AgentRunState(task_id="t000")
    everything = stack.call(state, "outcome_stats")
    assert not everything.is_error, everything.text
    assert f"n={N_EPISODES}" in everything.text and "success_rate=" in everything.text
    scenarios = {r.task_type for r in stack.tiny.records}
    smallest = min(scenarios, key=lambda s: sum(1 for r in stack.tiny.records if r.task_type == s))
    n_small = sum(1 for r in stack.tiny.records if r.task_type == smallest)
    narrow = stack.call(state, "outcome_stats", task_type=smallest)
    if n_small < stack.config.tools.min_group_n:
        assert narrow.text == "too few cases"
    else:  # the corpus is too evenly spread to hit the floor: the rate is shown instead
        assert "success_rate=" in narrow.text
    assert state.tool_calls_used == 2


def test_the_corpus_scene_digests_are_read_from_the_real_ground_truth(stack: Stack) -> None:
    found = corpus_scene_digests(stack.tiny.paths, stack.tools.catalog)
    assert found.n_episodes == N_EPISODES and found.n_unreadable == 0
    assert len(found.digests) == N_EPISODES  # one distinct sampler row per episode
    assert len(found.set_sha256) == 64
    # a fresh scene is not in the set; a corpus row hashes to a member (the harness's check)
    import hashlib

    from robosearch.schemas.er import canonical_json_bytes

    scene = AttemptScene.model_validate(make_task().scene)
    assert scene.sampled_params_sha256() not in found.digests
    truth = stack.tiny.paths.ground_truth(stack.tiny.records[0].episode_id)
    from json import loads

    from robosearch.storage.uri import read_bytes

    sampled = loads(read_bytes(truth))["sampled_params"]
    assert hashlib.sha256(canonical_json_bytes(sampled)).hexdigest() in found.digests
