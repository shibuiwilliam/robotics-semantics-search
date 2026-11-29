"""Per-profile default hard filters (``default_filters`` of ``profiles.yaml``; decision D-030).

The ``training_data_mining`` profile promises clean, successful rollouts; a ranking model cannot
guarantee that, a hard filter does. Checked here: the merge semantics (a filter of the query on the
same field wins), that EVERY entry path (``search``, ``search_by_example``, ``similar_to_segment``)
and EVERY recall leg carry the merged filters, that the other profiles stay untouched, the config
validation, and, on a planted corpus behind an exact-filter backend, that a mining query returns
zero corrupted candidates.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
import yaml

from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    SoftBoost,
)
from robosearch.search._orchestrator.config import (
    ProfilesConfig,
    ProfilesConfigError,
    default_profiles_path,
    load_profiles_config,
    parse_profiles_config,
)
from robosearch.search._orchestrator.defaults import describe_filter, merge_default_filters
from robosearch.search.orchestrator import ExampleQuery, SearchOrchestrator, SearchResponse
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    contract_manifest,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

pytestmark = pytest.mark.unit

MINING = RankingProfile.training_data_mining
SUCCESS = RangeFilter(field="params.task_success", eq=True)
STABLE = RangeFilter(field="params.physics_stability_score", gte=0.8)
DEFAULTS = (SUCCESS, STABLE)
NOTE_PREFIX = "default_filters applied: "


# ------------------------------------------------------------------------------ helpers
def _raw() -> dict[str, Any]:
    return yaml.safe_load(default_profiles_path().read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _config_with(mining: dict[str, object]) -> ProfilesConfig:
    raw = _raw()
    raw["profiles"] = {**raw["profiles"], "training_data_mining": mining}
    return parse_profiles_config(raw)


def _filters_of_requests(backend: FakeBackend) -> dict[str, tuple[RangeFilter, ...]]:
    return {r.leg_id: r.plan.hard_filters for r in backend.requests}


def _notes(response: SearchResponse) -> list[str]:
    return [n for n in response.notes if n.startswith("default_filters")]


def _corpus(n: int = 6) -> FakeBackend:
    docs = [doc(i, episode=i) for i in range(n)]
    ids = [d.segment_id for d in docs]
    return make_backend(docs, script={"bm25f": hits(*ids), "param_only": hits(*ids)})


# ------------------------------------------------------------------------------ config
def test_repository_defaults_only_training_data_mining_has_filters() -> None:
    cfg = load_profiles_config()
    assert cfg.get(MINING).default_filters == DEFAULTS
    assert next(f.eq for f in cfg.get(MINING).default_filters) is True  # a bool, not 1
    for p in RankingProfile:
        if p is not MINING:
            assert cfg.get(p).default_filters == (), p


def test_defaults_level_filters_are_inherited_by_every_profile_and_overridable() -> None:
    raw = _raw()
    raw["defaults"] = {
        **raw["defaults"],
        "default_filters": [{"field": "params.task_success", "eq": True}],
    }
    raw["profiles"] = {**raw["profiles"], "sim_config_match": {"default_filters": []}}
    cfg = parse_profiles_config(raw)
    assert cfg.get("scene_discovery").default_filters == (SUCCESS,)
    assert cfg.get("sim_config_match").default_filters == ()
    assert cfg.get(MINING).default_filters == DEFAULTS  # its own list replaces the inherited one


def test_in_alias_and_every_filter_mode_parse() -> None:
    cfg = _config_with(
        {
            "default_filters": [
                {"field": "params.failure_mode", "in": ["none", "slip"]},
                {"field": "params.object_mass_kg", "lte": 2.0},
                {"field": "params.robot_model", "eq": "franka_emika_panda"},
            ]
        }
    )
    flt = cfg.get(MINING).default_filters
    assert (
        flt[0].in_ == ("none", "slip") and flt[1].lte == 2.0 and flt[2].eq == "franka_emika_panda"
    )


@pytest.mark.parametrize(
    ("bad", "needle"),
    [
        ({"field": "params.task_succes", "eq": True}, "unknown filter field"),
        ({"field": "params.task_succes", "eq": True}, "params.task_success"),  # close match hint
        ({"field": "params.failure_mode", "eq": "exploded"}, "not one of"),
        ({"field": "params.failure_mode", "in": ["none", "exploded"]}, "not one of"),
        ({"field": "params.task_success", "eq": 1}, "bool"),
        ({"field": "params.task_success", "gte": 0.5}, "only eq/in"),
        ({"field": "params.physics_stability_score", "eq": "high"}, "numeric"),
        ({"field": "params.physics_stability_score"}, "exactly one"),
        ({"field": "params.physics_stability_score", "gte": 0.9, "lte": 0.1}, "gte must be"),
        ({"field": "params.task_success", "eq": True, "colour": "red"}, "colour"),
    ],
)
def test_invalid_default_filters_are_rejected_with_a_clear_error(
    bad: dict[str, object], needle: str
) -> None:
    with pytest.raises(ProfilesConfigError, match=needle):
        _config_with({"default_filters": [bad]})


def test_two_defaults_on_one_field_are_rejected() -> None:
    with pytest.raises(ProfilesConfigError, match="more than one filter"):
        _config_with(
            {
                "default_filters": [
                    {"field": "params.physics_stability_score", "gte": 0.5},
                    {"field": "params.physics_stability_score", "lte": 0.9},
                ]
            }
        )


def test_default_filters_must_be_a_list() -> None:
    with pytest.raises(ProfilesConfigError):
        _config_with({"default_filters": {"field": "params.task_success", "eq": True}})


# ------------------------------------------------------------------------------ merge unit
def test_merge_appends_defaults_after_the_plan_filters() -> None:
    mine = RangeFilter(field="params.object_mass_kg", lte=2.0)
    merged = merge_default_filters((mine,), DEFAULTS)
    assert merged.filters == (mine, SUCCESS, STABLE)
    assert merged.applied == DEFAULTS and merged.overridden == ()


def test_merge_same_field_plan_filter_wins_even_with_a_different_mode() -> None:
    relaxed = RangeFilter(field="params.physics_stability_score", gte=0.1)
    failed = RangeFilter(field="params.task_success", eq=False)
    merged = merge_default_filters((relaxed, failed), DEFAULTS)
    assert merged.filters == (relaxed, failed)  # nothing added, nothing dropped
    assert merged.applied == () and merged.overridden == DEFAULTS
    only_one = merge_default_filters((failed,), DEFAULTS)
    assert only_one.filters == (failed, STABLE) and only_one.overridden == (SUCCESS,)


def test_merge_without_defaults_is_the_identity() -> None:
    mine = (RangeFilter(field="params.object_mass_kg", lte=2.0),)
    merged = merge_default_filters(mine, ())
    assert merged.filters == mine and merged.applied == () and merged.overridden == ()


def test_describe_filter_is_compact_and_stable() -> None:
    assert describe_filter(SUCCESS) == "params.task_success=true"
    assert describe_filter(STABLE) == "params.physics_stability_score>=0.8"
    assert describe_filter(RangeFilter(field="params.object_mass_kg", gte=1, lte=2)) == (
        "params.object_mass_kg>=1 params.object_mass_kg<=2"
    )
    assert describe_filter(
        RangeFilter.model_validate({"field": "params.failure_mode", "in": ["none", "slip"]})
    ) == ("params.failure_mode in ['none', 'slip']")


# ------------------------------------------------------------------------------ search()
def test_search_adds_the_defaults_to_every_leg_of_the_profile() -> None:
    backend = _corpus()
    user = RangeFilter(field="params.object_mass_kg", lte=2.0)
    plan = ParsedSearchPlan(
        lexical_query="alpha",
        hard_filters=(user,),
        soft_boosts=(SoftBoost(filter=RangeFilter(field="params.robot_model", eq="x")),),
        event_query=EventQuery(
            tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP)
        ),
        ranking_profile=MINING,
    )
    with make_orchestrator(backend) as orch:
        response = orch.search(plan=plan)
    by_leg = _filters_of_requests(backend)
    assert set(by_leg) >= {"bm25f", "event_phrase", "param_only"}  # recall legs, soft boosts, gate
    for leg, flt in by_leg.items():
        assert flt == (user, SUCCESS, STABLE), leg
    assert response.plan.hard_filters == (user, SUCCESS, STABLE)  # plan debug shows them
    assert response.context.plan.hard_filters == (user, SUCCESS, STABLE)  # what the reranker saw
    assert response.to_result(debug=True).plan is not None
    assert _notes(response) == [
        NOTE_PREFIX + "['params.task_success=true', 'params.physics_stability_score>=0.8']"
    ]


def test_event_gate_membership_query_carries_the_defaults_too() -> None:
    docs = [doc(i, episode=i) for i in range(4)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(docs, script={"event_phrase": hits(*ids[:2]), "bm25f": hits(*ids)})
    plan = ParsedSearchPlan(
        lexical_query="alpha",
        event_query=EventQuery(tokens=(PhysicsEventType.FORCE_SPIKE_Z,)),
        ranking_profile=MINING,
    )
    cfg = load_profiles_config()
    gated = cfg.model_copy(
        update={
            "profiles": {
                p: s.model_copy(update={"event_gate": True, "recall_k": 2})
                for p, s in cfg.profiles.items()
            }
        }
    )
    with make_orchestrator(backend, profiles=gated) as orch:
        response = orch.search(plan=plan)
    event_requests = [r for r in backend.requests if r.leg_id == "event_phrase"]
    assert len(event_requests) == 2  # the displayed leg and the uncapped membership query
    assert all(r.plan.hard_filters == DEFAULTS for r in event_requests)
    assert set(response.displayed_ids) <= set(ids[:2])


def test_query_filter_on_the_same_field_wins_and_is_noted() -> None:
    backend = _corpus()
    failed = RangeFilter(field="params.task_success", eq=False)
    with make_orchestrator(backend) as orch:
        response = orch.search("alpha", filters=[failed], profile=MINING)
    for flt in _filters_of_requests(backend).values():
        assert flt == (failed, STABLE)
    assert _notes(response) == [
        NOTE_PREFIX + "['params.physics_stability_score>=0.8']",
        "default_filters overridden by the query: ['params.task_success']",
    ]


def test_query_overriding_both_defaults_adds_nothing() -> None:
    backend = _corpus()
    own = (
        RangeFilter.model_validate({"field": "params.task_success", "in": [True, False]}),
        RangeFilter(field="params.physics_stability_score", gte=0.0),
    )
    with make_orchestrator(backend) as orch:
        response = orch.search("alpha", filters=own, profile=MINING)
    assert all(f == own for f in _filters_of_requests(backend).values())
    assert response.plan.hard_filters == own
    assert not [n for n in response.notes if n.startswith(NOTE_PREFIX)]


def test_profile_argument_selects_the_defaults_after_routing() -> None:
    """The defaults follow the FINAL profile (the router's, an explicit override, a given plan)."""
    backend = _corpus()
    with make_orchestrator(backend) as orch:
        orch.search(plan=ParsedSearchPlan(lexical_query="alpha", ranking_profile=MINING))
        orch.search(
            plan=ParsedSearchPlan(
                lexical_query="alpha", ranking_profile=RankingProfile.scene_discovery
            ),
            profile=MINING,
        )
    assert [r.plan.hard_filters for r in backend.requests if r.leg_id == "bm25f"] == [DEFAULTS] * 2


@pytest.mark.parametrize("profile", [p for p in RankingProfile if p is not MINING])
def test_other_profiles_are_untouched(profile: RankingProfile) -> None:
    backend = _corpus()
    user = RangeFilter(field="params.object_mass_kg", lte=2.0)
    plan = ParsedSearchPlan(lexical_query="alpha", hard_filters=(user,), ranking_profile=profile)
    with make_orchestrator(backend) as orch:
        response = orch.search(plan=plan)
    assert response.plan == plan
    assert all(f == (user,) for f in _filters_of_requests(backend).values())
    assert _notes(response) == []


def test_defaults_alone_do_not_turn_a_signal_less_query_into_a_listing() -> None:
    """``param_only`` is the sole source only for queries that carry their own hard filters."""
    docs = [doc(i, episode=i) for i in range(3)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(docs, script={"param_only": hits(*ids), "bm25f": hits(*ids)})
    # a text whose only leg cannot run (no embedder): vectors skipped, no lexical query
    plan = ParsedSearchPlan(ranking_profile=MINING)
    with make_orchestrator(backend) as orch:
        response = orch.search(plan=plan)
    assert backend.requests == [] and response.candidates == ()
    # ... but the same query with a user filter keeps the filter-only listing, defaults included
    user = RangeFilter(field="params.object_mass_kg", lte=2.0)
    with make_orchestrator(backend) as orch:
        listing = orch.search(plan=ParsedSearchPlan(hard_filters=(user,), ranking_profile=MINING))
    assert [r.leg_id for r in backend.requests] == ["param_only"]
    assert backend.requests[0].plan.hard_filters == (user, SUCCESS, STABLE)
    assert len(listing.candidates) == 3


def test_param_targets_come_from_the_query_not_from_the_defaults() -> None:
    cfg = _config_with(
        {"default_filters": [{"field": "params.object_mass_kg", "gte": 1.0, "lte": 1.0}]}
    )
    backend = _corpus()
    with make_orchestrator(backend, profiles=cfg) as orch:
        response = orch.search(plan=ParsedSearchPlan(lexical_query="alpha", ranking_profile=MINING))
    assert response.context.param_targets == {}
    assert response.plan.hard_filters[-1].field == "params.object_mass_kg"


# ------------------------------------------------------------------------------ example paths
def test_search_by_example_adds_the_defaults() -> None:
    backend = _corpus()
    example = next(iter(backend.docs.values()))
    user = RangeFilter(field="params.object_mass_kg", lte=2.0)
    with make_orchestrator(backend) as orch:
        response = orch.search_by_example(
            ExampleQuery(
                segment_id=example.segment_id,
                profile=MINING,
                filters=(user,),
                use_segment_waveform=False,
            )
        )
    assert backend.requests, "the example's legs must have run"
    for leg, flt in _filters_of_requests(backend).items():
        assert flt == (user, SUCCESS, STABLE), leg
    assert response.plan.hard_filters == (user, SUCCESS, STABLE)
    assert len(_notes(response)) == 1


def test_search_by_example_default_profile_stays_unfiltered() -> None:
    backend = _corpus()
    example = next(iter(backend.docs.values()))
    with make_orchestrator(backend) as orch:  # sensor_anomaly_debug by default
        response = orch.search_by_example(
            ExampleQuery(segment_id=example.segment_id, use_segment_waveform=False)
        )
    assert all(f == () for f in _filters_of_requests(backend).values())
    assert _notes(response) == []


def test_similar_to_segment_keeps_its_own_filters_and_adds_the_defaults() -> None:
    backend = _corpus()
    example = next(iter(backend.docs.values()))
    user = RangeFilter(field="params.object_mass_kg", lte=2.0)
    with make_orchestrator(backend) as orch:
        response = orch.similar_to_segment(example.segment_id, profile=MINING, filters=[user])
    assert backend.requests
    for leg, flt in _filters_of_requests(backend).items():
        assert flt == (user, SUCCESS, STABLE), leg
    assert response.plan.hard_filters == (user, SUCCESS, STABLE)
    assert example.segment_id not in response.displayed_ids  # the example is still excluded


def test_similar_to_segment_user_override_wins_and_default_profile_is_untouched() -> None:
    backend = _corpus()
    example = next(iter(backend.docs.values()))
    failed = RangeFilter(field="params.task_success", eq=False)
    with make_orchestrator(backend) as orch:
        orch.similar_to_segment(
            example.segment_id, profile="training_data_mining", filters=[failed]
        )
        assert {f for f in _filters_of_requests(backend).values()} == {(failed, STABLE)}
        backend.requests.clear()
        orch.similar_to_segment(example.segment_id)  # scene_discovery
    assert {f for f in _filters_of_requests(backend).values()} == {()}


# ------------------------------------------------------------------------------ planted corpus
N_PLANTED = 12


def _planted_docs() -> list[SegmentDocument]:
    """12 one-segment episodes; 4 clean successes, the rest corrupted or failed (all "alpha")."""
    spec: list[dict[str, object]] = [
        {},  # 0 clean
        {"params__physics_stability_score": 0.8},  # 1 boundary: kept (gte is inclusive)
        {
            "params__task_success": False,
            "params__failure_mode": "divergence",
            "params__physics_stability_score": 0.3,
        },  # 2 diverged
        {"params__physics_stability_score": 0.55},  # 3 'successful' but unstable
        {"params__task_success": False, "params__failure_mode": "slip"},  # 4 clean failure
        {
            "params__task_success": False,
            "params__failure_mode": "drop",
            "params__physics_stability_score": 0.2,
        },  # 5 failed and unstable
        {},  # 6 clean
        {"params__physics_stability_score": 0.79},  # 7 just below
        {"params__task_success": False, "params__failure_mode": "divergence"},  # 8 diverged
        {
            "params__task_success": False,
            "params__failure_mode": "timeout",
            "params__physics_stability_score": 0.99,
        },  # 9 timeout
        {"params__physics_stability_score": 0.95},  # 10 clean
        {"params__task_success": False, "params__failure_mode": "collision"},  # 11
    ]
    return [doc(i, episode=i, **overrides) for i, overrides in enumerate(spec)]


def _is_corrupted(d: SegmentDocument) -> bool:
    return str(d.params.failure_mode) == "divergence" or d.params.physics_stability_score < 0.8


def _is_clean_success(d: SegmentDocument) -> bool:
    return d.params.task_success and d.params.physics_stability_score >= 0.8


@pytest.fixture(scope="module")
def planted() -> tuple[ReferenceIndexBackend, dict[str, SegmentDocument]]:
    docs = _planted_docs()
    assert len(docs) == N_PLANTED and sum(_is_corrupted(d) for d in docs) >= 5
    backend = ReferenceIndexBackend(None, contract_manifest())
    report = backend.feed(docs)
    assert report.n_failed == 0
    return backend, {d.segment_id: d for d in docs}


def _shown(response: SearchResponse, docs: dict[str, SegmentDocument]) -> Sequence[SegmentDocument]:
    return [docs[i] for i in response.displayed_ids]


def test_planted_mining_search_returns_no_corrupted_or_failed_candidate(
    planted: tuple[ReferenceIndexBackend, dict[str, SegmentDocument]],
) -> None:
    backend, docs = planted
    expected = {sid for sid, d in docs.items() if _is_clean_success(d)}
    assert len(expected) == 4
    with SearchOrchestrator(backend) as orch:
        control = orch.search(plan=ParsedSearchPlan(lexical_query="alpha"), top_k=50)
        mining = orch.search(
            plan=ParsedSearchPlan(lexical_query="alpha", ranking_profile=MINING), top_k=50
        )
    assert len(control.displayed_ids) == N_PLANTED  # the corpus really holds the bad episodes
    assert any(_is_corrupted(d) for d in _shown(control, docs))
    assert set(mining.displayed_ids) == expected
    assert not [d for d in _shown(mining, docs) if _is_corrupted(d) or not d.params.task_success]


def test_planted_mining_example_paths_return_no_corrupted_candidate(
    planted: tuple[ReferenceIndexBackend, dict[str, SegmentDocument]],
) -> None:
    backend, docs = planted
    expected = {sid for sid, d in docs.items() if _is_clean_success(d)}
    clean_example = next(iter(expected))
    bad_example = next(sid for sid, d in docs.items() if _is_corrupted(d))
    with SearchOrchestrator(backend) as orch:
        for example in (clean_example, bad_example):  # even an example that is itself corrupted
            sim = orch.similar_to_segment(example, profile=MINING, top_k=50)
            byex = orch.search_by_example(
                ExampleQuery(
                    segment_id=example,
                    profile=MINING,
                    top_k=50,
                    include_example=True,
                    use_segment_waveform=False,
                )
            )
            for response in (sim, byex):
                shown = _shown(response, docs)
                assert shown and not [d for d in shown if _is_corrupted(d)]
                assert set(response.displayed_ids) <= expected
        # control: without the profile the same example query surfaces corrupted episodes
        plain = orch.similar_to_segment(clean_example, top_k=50)
        assert any(_is_corrupted(d) for d in _shown(plain, docs))


def test_planted_filter_only_mining_listing_is_clean(
    planted: tuple[ReferenceIndexBackend, dict[str, SegmentDocument]],
) -> None:
    backend, docs = planted
    with SearchOrchestrator(backend) as orch:
        response = orch.search(
            plan=ParsedSearchPlan(
                hard_filters=(RangeFilter(field="params.object_mass_kg", lte=5.0),),
                ranking_profile=MINING,
            ),
            top_k=50,
        )
    assert response.displayed_ids
    assert not [d for d in _shown(response, docs) if _is_corrupted(d) or not d.params.task_success]


def test_planted_user_filter_on_the_same_field_wins_on_a_real_backend(
    planted: tuple[ReferenceIndexBackend, dict[str, SegmentDocument]],
) -> None:
    backend, docs = planted
    with SearchOrchestrator(backend) as orch:
        response = orch.search(
            "alpha",
            profile=MINING,
            filters=[RangeFilter(field="params.task_success", eq=False)],
            top_k=50,
        )
    shown = _shown(response, docs)
    assert shown and all(not d.params.task_success for d in shown)  # the user's filter
    assert all(d.params.physics_stability_score >= 0.8 for d in shown)  # the remaining default
