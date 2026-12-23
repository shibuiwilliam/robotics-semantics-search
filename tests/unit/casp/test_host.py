"""``SearchHost``: plan building, the ``within`` modes, refusals and the SDK contract.

The orchestrator is a recording fake: these tests pin what the host hands to it (the plan it
builds itself, the shaping, the ``candidate_filter``) and what it reports back. The real
orchestrator is exercised by ``test_cli_casp.py`` and by the real-lake check of the task report.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from robosearch.casp.base import SearchPrimitiveHost
from robosearch.casp.host import HostRefusedError, OrchestratorLike, SearchHost
from robosearch.casp.sdk import SdkEnv, build_primitives
from robosearch.casp.sdk.retrieval import WITHIN_HARD_FILTER_MAX_IDS, make_nms_hook
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    CASP_SEARCH_MAX_TOP_K,
    CandidatePayload,
    EventQuery,
    EvidencePins,
    OutcomeRelation,
    ParsedSearchPlan,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.usecases import default_usecases
from tests.unit.casp.sdk._fakes import (
    RUN_ID,
    FakeBackend,
    FakeCatalog,
    build_family_corpus,
    default_structure,
    eid,
    make_payload,
)

pytestmark = pytest.mark.unit

PINS = EvidencePins(
    index_manifest_hash="a" * 64, catalog_run_id=RUN_ID, corpus_fingerprint="fingerprint"
)


@dataclass
class FakeOrchestrator:
    """Records the arguments of ``search`` and ``similar_request``; returns a canned response."""

    candidates: tuple[CandidatePayload, ...] = ()
    n_fused: int = 7
    n_fused_before_filter: int = 9
    searches: list[dict[str, Any]] = field(default_factory=lambda: [])
    similars: list[dict[str, Any]] = field(default_factory=lambda: [])

    @property
    def usecases(self) -> Any:
        return default_usecases()

    def _response(self) -> Any:
        return SimpleNamespace(
            query_id="q-1",
            candidates=self.candidates,
            scores=tuple(1.0 / (i + 1) for i in range(len(self.candidates))),
            n_fused=self.n_fused,
            n_fused_before_filter=self.n_fused_before_filter,
        )

    def search(self, text: str | None = None, **kwargs: Any) -> Any:
        self.searches.append({"text": text, **kwargs})
        return self._response()

    def similar_request(self, segment_id: str, **kwargs: Any) -> Any:
        self.similars.append({"segment_id": segment_id, **kwargs})
        return self._response()


def make_host(
    orchestrator: FakeOrchestrator | None = None, *, embedders: bool = True
) -> tuple[SearchHost, FakeOrchestrator]:
    fake = orchestrator or FakeOrchestrator()
    host = SearchHost(
        cast("OrchestratorLike", fake),
        index_name="bench-diverse",
        pins=PINS,
        embedders_available=embedders,
    )
    return host, fake


def flt(field_name: str, **kwargs: Any) -> RangeFilter:
    return RangeFilter.model_validate({"field": field_name, **kwargs})


def plan_of(fake: FakeOrchestrator) -> ParsedSearchPlan:
    plan = fake.searches[-1]["plan"]
    assert isinstance(plan, ParsedSearchPlan)
    return plan


# ------------------------------------------------------------------------------- identity
def test_the_host_is_a_search_primitive_host_with_no_write_or_raw_ranking_method() -> None:
    host, _ = make_host()
    assert isinstance(host, SearchPrimitiveHost)
    assert host.index_name == "bench-diverse" and host.embedders_available is True
    assert host.pins() == PINS
    for name in ("recall", "feed", "delete", "append_episodes", "fetch", "candidate_filter"):
        assert not hasattr(host, name), name
    assert make_host(embedders=False)[0].embedders_available is False


def test_host_source_never_calls_recall_and_imports_no_ltr_or_index() -> None:
    path = Path(__file__).resolve().parents[3] / "src" / "robosearch" / "casp" / "host.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"recall", "feed", "delete", "fetch"}, node.lineno
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(
                ("robosearch.ltr", "robosearch.index", "robosearch.api", "robosearch.pipeline")
            ), node.module


# ------------------------------------------------------------------------------- the plan
def test_the_host_builds_the_plan_itself_and_a_policy_cannot_reach_boosts_or_waveforms() -> None:
    host, fake = make_host()
    event = EventQuery(tokens=(PhysicsEventType.GRASP_ACQUIRED, PhysicsEventType.TANGENTIAL_SLIP))
    flts = (flt("params.task_type", eq="stack"),)
    result = host.search(
        text="slip while lifting",
        filters=flts,
        event=event,
        profile=RankingProfile.sensor_anomaly_debug,
        top_k=11,
    )
    call = fake.searches[0]
    plan = plan_of(fake)
    assert call["text"] == "slip while lifting" and call["top_k"] == 11
    assert plan.lexical_query == "slip while lifting"
    assert plan.hard_filters == flts and plan.event_query == event
    assert plan.ranking_profile is RankingProfile.sensor_anomaly_debug
    assert plan.soft_boosts == () and plan.vector_queries == () and plan.ts_query_waveform is None
    assert call["candidate_filter"] is None and call["usecase"] is None
    assert call["shaping"] == ResultShaping(max_per_episode=None, exclude_same_episode=False)
    assert (result.query_id, result.within_mode) == ("q-1", "none")
    assert (result.n_fused, result.n_fused_before_filter) == (7, 9)
    assert host.calls == 1


def test_profile_defaults_to_scene_discovery_and_a_preset_decides_when_given() -> None:
    host, fake = make_host()
    host.search(text="x")
    assert plan_of(fake).ranking_profile is RankingProfile.scene_discovery
    host.search(text="x", usecase="dataset_curation")
    preset = default_usecases().get("dataset_curation")
    assert plan_of(fake).ranking_profile is preset.ranking_profile
    assert fake.searches[-1]["usecase"] == preset
    shaping = fake.searches[-1]["shaping"]
    assert shaping == ResultShaping(max_per_episode=1, exclude_same_episode=True)
    host.search(
        text="x",
        usecase="dataset_curation",
        max_per_episode=3,
        profile=RankingProfile.sim_config_match,
    )
    assert fake.searches[-1]["shaping"].max_per_episode == 3
    assert plan_of(fake).ranking_profile is RankingProfile.sim_config_match


def test_an_unknown_preset_is_a_value_error() -> None:
    host, _ = make_host()
    with pytest.raises(ValueError, match="nope"):
        host.search(text="x", usecase="nope")


# ------------------------------------------------------------------------------- within
def test_within_episodes_is_an_exact_in_filter_merged_with_the_policys_filters() -> None:
    host, fake = make_host()
    keep = flt("params.task_type", eq="stack")
    result = host.search(text="x", filters=(keep,), within_episode_ids=[eid(3), eid(1), eid(3)])
    plan = plan_of(fake)
    assert plan.hard_filters[0] == keep
    within = plan.hard_filters[-1]
    assert within.field == "episode_id" and within.in_ == (eid(1), eid(3))  # sorted, distinct
    assert len(plan.hard_filters) == 2
    assert fake.searches[0]["candidate_filter"] is None
    assert result.within_mode == "hard_filter"


def test_within_segments_filters_on_segment_id() -> None:
    host, fake = make_host()
    ids = [f"{eid(1)}:event_phase:0001", f"{eid(2)}:event_phase:0000"]
    result = host.search(text="x", within_segment_ids=ids)
    within = plan_of(fake).hard_filters[-1]
    assert within.field == "segment_id" and within.in_ == tuple(sorted(ids))
    assert result.within_mode == "hard_filter"


def test_within_is_intersected_with_a_filter_the_policy_gave_on_the_same_field() -> None:
    host, fake = make_host()
    host.search(
        text="x",
        filters=(flt("episode_id", **{"in": [eid(1), eid(2), eid(9)]}),),
        within_episode_ids=[eid(2), eid(3)],
    )
    filters = plan_of(fake).hard_filters
    assert len(filters) == 1 and filters[0].in_ == (eid(2),)
    host.search(
        text="x", filters=(flt("episode_id", eq=eid(3)),), within_episode_ids=[eid(2), eid(3)]
    )
    assert plan_of(fake).hard_filters[0].in_ == (eid(3),)


def test_an_empty_intersection_returns_nothing_without_a_search() -> None:
    host, fake = make_host()
    result = host.search(
        text="x", filters=(flt("episode_id", eq=eid(1)),), within_episode_ids=[eid(2)]
    )
    assert fake.searches == []
    assert result.candidates == () and result.n_fused == 0 and result.within_mode == "hard_filter"


def test_the_cap_is_the_single_rule_of_the_sdk() -> None:
    host, fake = make_host()
    at_cap = [f"01JD8Z3X6QK4M7N9P2R5T8{i:04d}" for i in range(WITHIN_HARD_FILTER_MAX_IDS)]
    assert host.search(text="x", within_episode_ids=at_cap).within_mode == "hard_filter"
    over = [*at_cap, "01JD8Z3X6QK4M7N9P2R5T89999"]
    result = host.search(text="x", within_episode_ids=over)
    assert result.within_mode == "post_filter"
    plan = plan_of(fake)
    assert all(f.field != "episode_id" for f in plan.hard_filters)  # no hard filter above the cap
    keep = fake.searches[-1]["candidate_filter"]
    assert callable(keep)
    assert keep(f"{over[0]}:event_phase:0000") is True
    assert keep("01JDOTHEREPISODE000000000X:event_phase:0000") is False


def test_post_filter_over_segments_keeps_exactly_the_given_segment_ids() -> None:
    host, fake = make_host()
    ids = [f"{eid(i)}:event_phase:{i:04d}" for i in range(WITHIN_HARD_FILTER_MAX_IDS + 1)]
    result = host.search(text="x", within_segment_ids=ids)
    assert result.within_mode == "post_filter"
    keep = cast("Callable[[str], bool]", fake.searches[0]["candidate_filter"])
    assert keep(ids[5]) and not keep(f"{eid(5)}:event_phase:9999")


# ------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("top_k", [0, -1, CASP_SEARCH_MAX_TOP_K + 1, True, 2.5, "5"])
def test_a_bad_top_k_is_refused(top_k: Any) -> None:
    host, fake = make_host()
    with pytest.raises(HostRefusedError):
        host.search(text="x", top_k=top_k)
    with pytest.raises(HostRefusedError):
        host.similar("seg", top_k=top_k)
    assert fake.searches == [] and fake.similars == []


def test_other_bypass_attempts_are_refused() -> None:
    host, fake = make_host()
    with pytest.raises(HostRefusedError, match="at most one"):
        host.search(text="x", within_episode_ids=[eid(1)], within_segment_ids=["s"])
    with pytest.raises(HostRefusedError, match="max_per_episode"):
        host.search(text="x", max_per_episode=0)
    with pytest.raises(HostRefusedError, match="not one string"):
        host.search(text="x", within_episode_ids=eid(1))
    with pytest.raises(HostRefusedError, match="non-empty strings"):
        host.search(text="x", within_episode_ids=[eid(1), ""])
    with pytest.raises(HostRefusedError, match="non-empty strings"):
        host.search(text="x", within_episode_ids=cast("Sequence[str]", [1]))
    with pytest.raises(HostRefusedError, match="segment_id"):
        host.similar("")
    assert fake.searches == [] and fake.similars == []
    for argument in ("plan", "candidate_filter", "shaping", "soft_boosts", "waveform"):
        extra: dict[str, Any] = {argument: object()}
        with pytest.raises(TypeError):
            host.search(text="x", **extra)


# ------------------------------------------------------------------------------- similar
def test_similar_passes_the_variation_and_the_counts_through() -> None:
    host, fake = make_host(FakeOrchestrator(n_fused=4, n_fused_before_filter=4))
    variation = VariationRequest(
        keep=(VariationAxis.robot_model,),
        vary=(VariationAxis.friction_bin,),
        outcome=OutcomeRelation.opposite,
    )
    result = host.similar("seg-1", top_k=5, variation=variation, max_per_episode=2)
    call = fake.similars[0]
    assert call["segment_id"] == "seg-1" and call["top_k"] == 5 and call["max_per_episode"] == 2
    assert call["keep"] == ("robot_model",) and call["vary"] == ("friction_bin",)
    assert call["outcome"] == "opposite" and call["usecase"] is None
    assert result.within_mode == "none" and result.n_fused == 4
    host.similar("seg-1")
    assert fake.similars[1]["keep"] is None and fake.similars[1]["outcome"] is None
    assert host.calls == 2


# ------------------------------------------------------------------------------- with the SDK
def sdk_world(candidates: Sequence[CandidatePayload]) -> tuple[Any, FakeOrchestrator, SearchHost]:
    host, fake = make_host(FakeOrchestrator(candidates=tuple(candidates)))
    records = build_family_corpus()
    backend = FakeBackend([])
    env = SdkEnv.open(
        FakeCatalog(records),
        IndexStructureReader(backend),
        run_id=RUN_ID,
        host=host,
        pins=PINS,
        nms=make_nms_hook(),
    )
    return build_primitives(env), fake, host


def test_the_sdk_search_over_the_host_returns_a_clean_set_in_each_within_mode() -> None:
    from robosearch.casp.sdk import SdkError

    docs = default_structure(eid(0), ["CONTACT_START", "GRASP_ACQUIRED"])
    ctx, fake, _host = sdk_world([make_payload(d) for d in docs])
    plain = ctx["search"](text="grasp", top_k=5)
    assert plain.nms_clean is True and len(plain.candidates) == len(docs)
    episodes = ctx["episodes"](task_type="pick_and_place")
    hard = ctx["search"](text="grasp", within=episodes, top_k=5)
    assert hard.nms_clean is True
    ids = plan_of(fake).hard_filters[-1].in_
    assert ids is not None and len(ids) == len(episodes.rows) <= WITHIN_HARD_FILTER_MAX_IDS
    many = [eid(i) for i in range(WITHIN_HARD_FILTER_MAX_IDS + 44)]
    post = ctx["search"](text="grasp", within=many, top_k=5)
    assert post.nms_clean is True
    assert callable(fake.searches[-1]["candidate_filter"])
    assert all(f.field != "episode_id" for f in plan_of(fake).hard_filters)
    with pytest.raises(SdkError):  # refused by the SDK before the host is reached
        ctx["search"](text="grasp", top_k=500)


def test_a_host_refusal_reaches_the_policy_as_a_scrubbed_search_error() -> None:
    from robosearch.casp.sdk import SdkError

    ctx, _fake, _host = sdk_world([])

    def refusing(*_a: object, **_k: object) -> Any:
        raise HostRefusedError("top_k must be in [1, 200]; see /Users/someone/secret/file")

    ctx_search = ctx["search"]
    host = _host
    host.search = refusing  # type: ignore[method-assign]
    with pytest.raises(SdkError) as info:
        ctx_search(text="x", top_k=5)
    assert info.value.code == "SearchRefused"
    assert "/Users/" not in info.value.message and "<path>" in info.value.message


def test_usecase_objects_pass_the_type_the_orchestrator_expects() -> None:
    host, fake = make_host()
    host.search(text="x", usecase="scene_browse")
    assert isinstance(fake.searches[0]["usecase"], UseCasePreset)
