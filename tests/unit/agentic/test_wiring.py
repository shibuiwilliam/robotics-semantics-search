"""The real corpus side of an E1 run, over fakes: scene digests, the index-backed catalog, tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from robosearch.agentic.base import AgentRunState
from robosearch.agentic.config import load_agent_config
from robosearch.agentic.fakes import FakeToolbox
from robosearch.agentic.tools import EmptyToolbox, RoboSearchToolbox
from robosearch.agentic.wiring import (
    CorpusTools,
    IndexBackedCatalog,
    corpus_info,
    corpus_scene_digests,
    open_corpus_tools,
)
from robosearch.providers.base import ERToolCall
from robosearch.schemas import RecallChannel, RecallRequest, ScoredId, SegmentDocument
from robosearch.schemas.er import canonical_json_bytes
from robosearch.sim.attempt import AttemptScene
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from tests.unit.agentic._fakes import (
    EPISODE_IDS,
    FakeCatalog,
    fake_draw,
    make_episode,
    make_segment_doc,
    make_task,
)

pytestmark = pytest.mark.unit


class FakeBackend:
    """Just the two methods ``segments_of`` uses; records the recall requests."""

    def __init__(self, docs: Sequence[SegmentDocument]) -> None:
        self._docs = list(docs)
        self.requests: list[RecallRequest] = []
        self.fetched: list[list[str]] = []

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        self.requests.append(request)
        (flt,) = request.plan.hard_filters
        assert flt.field == "episode_id"
        hits = [d for d in self._docs if d.episode_id == flt.eq]
        return [ScoredId(segment_id=d.segment_id, score=0.0) for d in hits[: request.k]]

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        self.fetched.append(list(segment_ids))
        by_id = {d.segment_id: d for d in self._docs}
        return [by_id[s] for s in segment_ids if s in by_id]


def test_segments_of_asks_the_index_with_an_exact_episode_filter() -> None:
    docs = [make_segment_doc(0), make_segment_doc(1)]
    backend = FakeBackend(docs)
    catalog = IndexBackedCatalog(FakeCatalog([make_episode(0), make_episode(1)]), backend)  # type: ignore[arg-type]
    found = catalog.segments_of(EPISODE_IDS[1])
    assert [d.segment_id for d in found] == [docs[1].segment_id]
    (request,) = backend.requests
    assert request.channel is RecallChannel.param_only and request.k == 512
    assert backend.fetched == [[docs[1].segment_id]]
    assert catalog.segments_of("01JD8Z3X6QK4M7N9P2R5T8V0WZ") == []  # unknown episode: no segments
    with pytest.raises(ValueError, match="max_segments"):
        IndexBackedCatalog(FakeCatalog([]), backend, max_segments=0)  # type: ignore[arg-type]


def test_the_episode_calls_pass_through_to_the_catalog() -> None:
    episodes = [make_episode(0), make_episode(1, success=False, mode="slip")]
    catalog = IndexBackedCatalog(FakeCatalog(episodes), FakeBackend([]))  # type: ignore[arg-type]
    assert catalog.get_episode(EPISODE_IDS[1]) == episodes[1]
    assert catalog.get_episode("nope") is None
    assert len(catalog.query_episodes(run_id="bench-diverse")) == 2
    assert catalog.query_episodes(run_id="other") == []


def test_get_episode_facts_reads_the_events_through_the_index(tmp_path: Path) -> None:
    """The toolbox's ``segments_of`` is the index lookup (the catalog table is empty)."""
    config = load_agent_config()
    doc = make_segment_doc(0)
    assert doc.event_sequence_tokens  # the fixture carries event tokens
    toolbox = RoboSearchToolbox(
        searcher=_NoSearch(),  # type: ignore[arg-type]
        catalog=IndexBackedCatalog(FakeCatalog([make_episode(0)]), FakeBackend([doc])),  # type: ignore[arg-type]
        declarations=config.search_declarations(),
    )
    state = AgentRunState(task_id="t000")
    state.returned_ids.add(EPISODE_IDS[0])
    result = toolbox.execute(
        ERToolCall(call_id="c", name="get_episode_facts", arguments={"episode_id": EPISODE_IDS[0]}),
        state,
    )
    assert not result.is_error, result.text
    first_token = doc.event_sequence_tokens.split()[0]
    assert f"events={first_token}" in result.text or first_token in result.text


class _NoSearch:
    usecases: Any = None


def _write_truth(lake: LakePaths, episode_id: str, sampled: dict[str, Any] | None) -> None:
    body: dict[str, Any] = {"episode_id": episode_id}
    if sampled is not None:
        body["sampled_params"] = sampled
    write_bytes(lake.ground_truth(episode_id), json.dumps(body).encode())


def test_scene_digests_hash_the_sampled_params_like_the_scene_does(tmp_path: Path) -> None:
    lake = LakePaths(root=(tmp_path / "lake").as_uri())
    scene = fake_draw("pick_and_place", "franka_panda", _rng(1))
    other = fake_draw("push_slide", "ur5e_2f85", _rng(2))
    episodes = [make_episode(0), make_episode(1), make_episode(2), make_episode(3)]
    _write_truth(lake, episodes[0].episode_id, dict(scene.params))
    _write_truth(lake, episodes[1].episode_id, dict(other.params))
    _write_truth(lake, episodes[2].episode_id, None)  # no sampled_params: unreadable
    # episodes[3] has no ground truth file at all: unreadable too
    found = corpus_scene_digests(lake, FakeCatalog(episodes))
    assert found.n_episodes == 4 and found.n_unreadable == 2
    assert found.digests == {scene.sampled_params_sha256(), other.sampled_params_sha256()}
    expected = hashlib.sha256(canonical_json_bytes(dict(scene.params))).hexdigest()
    assert scene.sampled_params_sha256() == expected in found.digests
    assert len(found.set_sha256) == 64
    assert found.set_sha256 == corpus_scene_digests(lake, FakeCatalog(episodes)).set_sha256
    only = corpus_scene_digests(lake, FakeCatalog(episodes), run_ids=["no-such-run"])
    assert only.n_episodes == 0 and not only.digests
    info = corpus_info(load_agent_config(), found, index_name="bench-diverse")
    assert info["unreadable"] == 2 and info["scene_digests"] == 2
    assert info["scene_digests_sha256"] == found.set_sha256


def _rng(seed: int) -> Any:
    import numpy as np

    return np.random.default_rng(seed)


def test_a_fresh_scene_collides_only_with_its_own_corpus_row(tmp_path: Path) -> None:
    lake = LakePaths(root=(tmp_path / "lake").as_uri())
    scene = AttemptScene.model_validate(make_task().scene)
    episode = make_episode(0)
    _write_truth(lake, episode.episode_id, dict(scene.params))
    found = corpus_scene_digests(lake, FakeCatalog([episode]))
    assert scene.sampled_params_sha256() in found.digests  # the harness would redraw this scene
    fresh = fake_draw("stack", "ur5e_2f85", _rng(99))
    assert fresh.sampled_params_sha256() not in found.digests


def test_the_toolbox_factory_gives_arm_n_nothing_and_arm_t_the_four_tools() -> None:
    config = load_agent_config()
    tools = CorpusTools(
        config=config,
        orchestrator=_NoSearch(),  # type: ignore[arg-type]
        catalog=IndexBackedCatalog(FakeCatalog([]), FakeBackend([])),  # type: ignore[arg-type]
        _closers=[],
    )
    task = make_task()
    assert isinstance(tools.toolbox_for(task, "n"), EmptyToolbox)
    arm_t = tools.toolbox_for(task, "t")
    assert {d.name for d in arm_t.declarations} == {
        "search_past_cases", "similar_to_current", "outcome_stats", "get_episode_facts",
    }  # fmt: skip
    assert tools.toolbox_for(task, "t") is not arm_t  # one toolbox (and exclusion set) per episode


def test_close_releases_in_reverse_order_once() -> None:
    order: list[str] = []
    tools = CorpusTools(
        config=load_agent_config(),
        orchestrator=_NoSearch(),  # type: ignore[arg-type]
        catalog=IndexBackedCatalog(FakeCatalog([]), FakeBackend([])),  # type: ignore[arg-type]
        _closers=[lambda: order.append("backend"), lambda: order.append("orchestrator")],
    )
    tools.close()
    tools.close()
    assert order == ["orchestrator", "backend"]


def test_opening_a_missing_index_is_a_file_not_found(tmp_path: Path) -> None:
    lake = LakePaths(root=(tmp_path / "lake").as_uri())
    with pytest.raises(FileNotFoundError, match="no index named 'absent'"):
        open_corpus_tools(lake=lake, index_path=tmp_path / "absent", config=load_agent_config())


def test_the_fake_toolbox_enforces_closed_references() -> None:
    toolbox = FakeToolbox(load_agent_config().search_declarations())
    state = AgentRunState(task_id="t000")

    def call(name: str, **arguments: Any) -> Any:
        return toolbox.execute(ERToolCall(call_id="c", name=name, arguments=arguments), state)

    assert call("get_episode_facts", episode_id="X" * 26).is_error
    found = call("search_past_cases", text="slip")
    assert not found.is_error and "case_id=" in found.text
    assert state.returned_ids  # the ids became legal references
    case_id = next(i for i in state.returned_ids if ":" in i)
    assert not call("similar_to_current", reference=case_id).is_error
    assert call("similar_to_current", reference="nope").is_error
    assert call("outcome_stats").text == "too few cases"
    assert call("mystery").is_error
    assert state.tool_calls_used == 6
