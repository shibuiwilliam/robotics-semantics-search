"""Use-case presets through ``SearchOrchestrator`` (ADR-0021 D-9, D-10; P6-C3).

* precedence request > preset > today's default for the profile, ``top_k``, the default filters,
  ``mmr_lambda`` and the shaping, including explicit nulls (scripted backend);
* the six repository presets on a reference (brute-force, exact-filter) backend over a fixture
  corpus built from ``tests.p6_fixtures``: every hit of every example query (EN and JA)
  satisfies the effective filters (preset and profile defaults), the preset's cap holds;
* a request without ``usecase`` runs exactly today's path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from robosearch.schemas import (
    LIST_FILTERABLE_FIELDS,
    FailureMode,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
    SearchRequest,
    SegmentDocument,
    UseCaseExample,
    UseCasePreset,
    VariationAxis,
)
from robosearch.search._orchestrator.config import ProfilesConfig
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse, request_shaping
from robosearch.search.query_router import default_router
from robosearch.search.usecases import (
    UnknownUseCaseError,
    UseCaseRegistry,
    default_usecases,
    preset_shaping,
)
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.p6_fixtures import (
    P6Episode,
    episode_segments,
    list_filter_matches,
    make_p6_segment,
    p6_corpus,
    p6_episodes,
)
from tests.unit.search.test_orchestrator_shaping import response_record, scripted_backend
from tests.unit.search.test_orchestrator_support import (
    AlignedText,
    FakeBackend,
    contract_manifest,
    profiles_with,
)

# --------------------------------------------------------------------------- presets under test

_EXAMPLES = (UseCaseExample(en="a", ja="あ"), UseCaseExample(en="b", ja="い"))


def _flt(field: str, **kw: object) -> RangeFilter:
    return RangeFilter.model_validate({"field": field, **kw})


FULL = UseCasePreset(
    name="full",
    description="every field set",
    ranking_profile=RankingProfile.sensor_anomaly_debug,
    default_filters=(
        _flt("params.task_success", eq=False),
        _flt("params.robot_model", eq="ur5e_2f85"),
        _flt("mjcf_entities", eq="table_top"),
    ),
    top_k=4,
    mmr_lambda=0.5,
    max_per_episode=2,
    exclude_same_episode=True,
    keep=(VariationAxis.robot_model,),
    example_queries=_EXAMPLES,
)
EMPTY = UseCasePreset(name="empty", description="nothing set", example_queries=_EXAMPLES)
MMR_ONLY = UseCasePreset(
    name="mmr_only", description="mmr only", mmr_lambda=0.5, example_queries=_EXAMPLES
)
SHAPE_ONLY = UseCasePreset(
    name="shape_only",
    description="shaping only",
    max_per_episode=1,
    exclude_same_episode=True,
    example_queries=_EXAMPLES,
)
OVER_PROFILE = UseCasePreset(
    name="over_profile",
    description="replaces a profile default",
    ranking_profile=RankingProfile.training_data_mining,
    default_filters=(_flt("params.task_success", eq=False),),
    example_queries=_EXAMPLES,
)
REGISTRY = UseCaseRegistry.of([FULL, EMPTY, MMR_ONLY, SHAPE_ONLY, OVER_PROFILE])

_ROBOT = {"field": "params.robot_model", "eq": "franka_panda"}


def _orch(
    backend: FakeBackend | ReferenceIndexBackend,
    *,
    profiles: ProfilesConfig | None = None,
    registry: UseCaseRegistry | None = REGISTRY,
    text: bool = False,
) -> SearchOrchestrator:
    return SearchOrchestrator(
        backend,
        text_embedder=AlignedText() if text else None,
        profiles=profiles,
        query_id_factory=lambda: "q-usecase",
        usecases=registry,
    )


def _request(**fields: object) -> SearchRequest:
    return SearchRequest.model_validate({"filters": [_ROBOT], **fields})


def _run(request: SearchRequest, **kw: Any) -> SearchResponse:
    with _orch(scripted_backend(), **kw) as orch:
        return orch.search_request(request)


def _episodes(r: SearchResponse) -> Counter[str]:
    return Counter(c.segment.episode_id for c in r.candidates)


def _reasons(r: SearchResponse) -> set[str]:
    return {s.reason for s in r.suppressed}


# --------------------------------------------------------------------------- no preset


def test_no_usecase_is_todays_call() -> None:
    request = _request(text=None, top_k=30)
    with _orch(scripted_backend()) as orch:
        today = orch.search(
            request.text,
            top_k=request.top_k,
            profile=request.ranking_profile,
            filters=request.filters,
            shaping=request_shaping(request),
        )
    for variant in (
        _request(top_k=30),
        _request(top_k=30, usecase=None),  # an explicit null names no preset
    ):
        for registry in (REGISTRY, None):
            got = _run(variant, registry=registry)
            assert response_record(got) == response_record(today)
            assert not any("usecase" in n for n in got.notes)


def test_unknown_usecase_is_refused() -> None:
    with pytest.raises(UnknownUseCaseError) as info:
        _run(_request(usecase="no_such_preset"))
    assert info.value.known == REGISTRY.names
    with pytest.raises(UnknownUseCaseError):  # the repository registry by default
        _run(_request(usecase="no_such_preset"), registry=None)


def test_registry_defaults_to_the_repository_presets() -> None:
    with _orch(scripted_backend(), registry=None) as orch:
        assert orch.usecases.names == default_usecases().names
    with _orch(scripted_backend()) as orch:
        assert orch.usecases is REGISTRY


# --------------------------------------------------------------------------- precedence


def test_profile_precedence() -> None:
    assert _run(_request(usecase="full")).ranking_profile is RankingProfile.sensor_anomaly_debug
    given = _run(_request(usecase="full", ranking_profile="training_data_mining"))
    assert given.ranking_profile is RankingProfile.training_data_mining
    # explicit null: today's default (the plan's own profile), not the preset's
    explicit_null = _run(_request(usecase="full", ranking_profile=None))
    today = _run(_request())
    assert explicit_null.ranking_profile is today.ranking_profile is RankingProfile.scene_discovery
    assert _run(_request(usecase="empty")).ranking_profile is RankingProfile.scene_discovery


def test_top_k_precedence() -> None:
    assert len(_run(_request(usecase="full")).candidates) == 4
    assert len(_run(_request(usecase="full", top_k=7)).candidates) == 7
    # the preset sets none: today's default (the request's default 20)
    assert len(_run(_request(usecase="empty")).candidates) == 20
    assert len(_run(_request(usecase="empty", top_k=3)).candidates) == 3


def test_mmr_lambda_precedence() -> None:
    with_preset = _run(_request(usecase="mmr_only", top_k=10))
    assert "usecase mmr_lambda: 0.5" in with_preset.notes
    assert "mmr_not_selected" in _reasons(with_preset)
    # identical to the profile carrying the same lambda
    profile_mmr = _run(_request(top_k=10), profiles=profiles_with(mmr_lambda=0.5))
    assert with_preset.displayed_ids == profile_mmr.displayed_ids
    assert with_preset.suppressed == profile_mmr.suppressed
    # a preset without mmr_lambda keeps the profile's (1.0: no MMR)
    empty = _run(_request(usecase="empty", top_k=10))
    assert "mmr_not_selected" not in _reasons(empty)
    assert empty.displayed_ids == _run(_request(top_k=10)).displayed_ids


def test_default_filters_tier_between_query_and_profile() -> None:
    resp = _run(_request(usecase="full"))
    flts = resp.plan.hard_filters
    assert flts == (
        RangeFilter.model_validate(_ROBOT),
        FULL.default_filters[0],
        FULL.default_filters[2],
    )
    assert resp.context.plan.hard_filters == flts  # logged with the reranker context
    assert "usecase applied: full" in resp.notes
    assert (
        "usecase default_filters applied: ['params.task_success=false', 'mjcf_entities=table_top']"
        in resp.notes
    )
    assert "usecase default_filters overridden by the query: ['params.robot_model']" in resp.notes
    # every leg gets them
    backend = scripted_backend()
    with _orch(backend) as orch:
        orch.search_request(_request(usecase="full"))
    assert backend.requests
    for rr in backend.requests:
        assert rr.plan.hard_filters == flts


def test_request_filter_replaces_the_preset_scalar_and_list_filters_are_anded() -> None:
    req = _request(
        usecase="full",
        filters=[
            _ROBOT,
            {"field": "params.task_success", "eq": True},
            {"field": "mjcf_entities", "eq": "object_box"},
        ],
    )
    flts = _run(req).plan.hard_filters
    assert [f.field for f in flts].count("params.task_success") == 1
    assert _flt("params.task_success", eq=True) in flts
    assert _flt("params.task_success", eq=False) not in flts
    assert _flt("mjcf_entities", eq="object_box") in flts
    assert _flt("mjcf_entities", eq="table_top") in flts  # ANDed, never replaced


def test_preset_filter_replaces_the_profile_default() -> None:
    resp = _run(_request(usecase="over_profile"))
    assert resp.ranking_profile is RankingProfile.training_data_mining
    flts = resp.plan.hard_filters
    assert _flt("params.task_success", eq=False) in flts
    assert _flt("params.task_success", eq=True) not in flts
    assert _flt("params.physics_stability_score", gte=0.8) in flts  # the profile's other default
    assert "default_filters overridden by the usecase: ['params.task_success']" in resp.notes
    assert "default_filters applied: ['params.physics_stability_score>=0.8']" in resp.notes
    # the request still wins over both tiers
    given = _run(
        _request(
            usecase="over_profile", filters=[_ROBOT, {"field": "params.task_success", "eq": True}]
        )
    )
    assert _flt("params.task_success", eq=True) in given.plan.hard_filters
    assert "default_filters overridden by the query: ['params.task_success']" in given.notes


def test_preset_filters_never_become_param_targets_or_filter_only() -> None:
    plain = _run(_request())
    preset = _run(_request(usecase="full", ranking_profile="scene_discovery"))
    assert preset.context.param_targets == plain.context.param_targets
    # the same filter given by the request does become a target (the test is sensitive)
    given = _run(_request(filters=[{"field": "params.robot_model", "eq": "ur5e_2f85"}]))
    assert given.context.param_targets != plain.context.param_targets
    # a signal-less plan stays signal-less: the preset's filters do not make it filter-only
    backend = scripted_backend()
    with _orch(backend) as orch:
        resp = orch.search(plan=ParsedSearchPlan(), usecase=FULL)
    assert backend.requests == []
    assert resp.candidates == ()


def test_shaping_precedence() -> None:
    full = _run(_request(usecase="full", top_k=50))
    assert max(_episodes(full).values()) <= 2
    assert "result shaping: max_per_episode=2, exclude_same_episode=true" in full.notes
    assert "exclude_same_episode ignored: the query has no seed segment" in full.notes
    capped = _run(_request(usecase="full", top_k=50, max_per_episode=1))
    assert len(_episodes(capped)) == len(capped.candidates)
    # explicit nulls switch the preset's shaping off: today's output for the same request
    off = _run(
        _request(usecase="shape_only", top_k=50, max_per_episode=None, exclude_same_episode=None)
    )
    plain = _run(_request(top_k=50))
    assert max(_episodes(plain).values()) > 1
    assert off.displayed_ids == plain.displayed_ids
    assert not any(n.startswith("result shaping") for n in off.notes)
    on = _run(_request(usecase="shape_only", top_k=50))
    assert len(_episodes(on)) == len(on.candidates)
    assert request_shaping(_request(usecase="shape_only"), preset_shaping(SHAPE_ONLY)) == (
        preset_shaping(SHAPE_ONLY)
    )


def test_exclusion_precedence_with_a_seed_segment() -> None:
    seed_ep = p6_episodes()[3]
    seed = make_p6_segment(seed_ep, 4).segment_id
    plain = _run(SearchRequest(example_segment_id=seed, top_k=30))
    assert seed_ep.episode_id in _episodes(plain)
    preset = _run(SearchRequest(example_segment_id=seed, top_k=30, usecase="shape_only"))
    assert seed_ep.episode_id not in _episodes(preset)
    given = _run(
        SearchRequest(
            example_segment_id=seed, top_k=30, usecase="shape_only", exclude_same_episode=False
        )
    )
    assert seed_ep.episode_id in _episodes(given)


def test_keep_vary_of_a_preset_are_noted_as_ignored_on_search() -> None:
    resp = _run(_request(usecase="full"))
    assert (
        "usecase keep/vary/outcome ignored: they apply only to similar-segment search "
        "(keep=['robot_model'], vary=[], outcome=None)"
    ) in resp.notes
    assert not any("keep/vary" in n for n in _run(_request(usecase="empty")).notes)


def test_usecase_on_similar_and_example_entry_points() -> None:
    seed = make_p6_segment(p6_episodes()[3], 4).segment_id
    with _orch(scripted_backend()) as orch:
        sim = orch.similar_to_segment(seed, top_k=10, usecase=MMR_ONLY)
        plain = orch.similar_to_segment(seed, top_k=10)
    assert "usecase applied: mmr_only" in sim.notes
    assert "mmr_not_selected" in _reasons(sim)
    assert "mmr_not_selected" not in _reasons(plain)


# --------------------------------------------------------------------------- repository presets


def _extra_episodes() -> tuple[P6Episode, ...]:
    """Longer episodes (12 segments: three NMS survivors each, so a cap of 1 or 2 has work)
    matching the D-10 example queries, plus near misses the preset or profile filters must
    remove."""
    long = 12
    return (
        P6Episode(
            number=100,
            task_type="lift_and_hold_with_disturbance",
            object_mass_kg=1.0,
            task_success=False,
            failure_mode=FailureMode.slip,
            n_segments=long,
        ),
        P6Episode(
            number=101,
            robot_model="ur5e_2f85",
            task_type="stack",
            shape="box",
            n_stack_base=1,
            task_success=False,
            failure_mode=FailureMode.slip,
            n_segments=long,
        ),
        P6Episode(number=102, task_type="bin_place", shape="capsule", n_segments=long),
        P6Episode(
            number=103, task_type="bin_place", shape="capsule", task_success=False, n_segments=long
        ),
        P6Episode(
            number=104,
            task_type="cluttered_pick",
            shape="cylinder",
            n_obstacles=1,
            n_distractors=2,
            n_segments=long,
        ),
        P6Episode(
            number=105,
            robot_model="ur5e_2f85",
            task_type="cluttered_pick",
            shape="cylinder",
            n_obstacles=2,
            n_distractors=3,
            task_success=False,
            n_segments=long,
        ),
        P6Episode(
            number=106,
            task_type="push_slide",
            shape="sphere",
            surface_friction=0.3,
            n_segments=long,
        ),
        P6Episode(
            number=107,
            robot_model="ur5e_2f85",
            task_type="shelf_place",
            task_success=False,
            n_segments=long,
        ),
        P6Episode(number=108, task_type="shelf_place", n_segments=long),
        P6Episode(number=109, task_type="stack", shape="cylinder", n_stack_base=2, n_segments=long),
        P6Episode(
            number=110,
            robot_model="ur5e_2f85",
            shape="cylinder",
            object_mass_kg=0.8,
            surface_friction=0.4,
            task_success=False,
            n_segments=long,
        ),
        P6Episode(
            number=111, robot_model="ur5e_2f85", task_type="stack", n_stack_base=2, n_segments=long
        ),
        P6Episode(
            number=112,
            task_type="push_slide",
            shape="sphere",
            surface_friction=0.4,
            n_segments=long,
        ),
    )


def preset_corpus() -> tuple[SegmentDocument, ...]:
    return (*p6_corpus(), *(d for ep in _extra_episodes() for d in episode_segments(ep)))


@pytest.fixture(scope="module")
def reference_orch() -> Iterator[SearchOrchestrator]:
    backend = ReferenceIndexBackend(None, contract_manifest())
    report = backend.feed(preset_corpus())
    assert report.n_failed == 0
    with _orch(backend, registry=None, text=True) as orch:
        yield orch


def _value(doc: SegmentDocument, path: str) -> object:
    obj: object = doc
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def holds(doc: SegmentDocument, f: RangeFilter) -> bool:
    """Oracle of one hard filter (scalar fields here; list fields via ``list_filter_matches``)."""
    if f.field in LIST_FILTERABLE_FIELDS:
        return list_filter_matches(doc.mjcf_entities, f)
    value = _value(doc, f.field)
    if f.eq is not None:
        return value == f.eq
    if f.in_ is not None:
        return value in f.in_
    assert isinstance(value, (int, float))
    return (f.gte is None or value >= f.gte) and (f.lte is None or value <= f.lte)


def _queries() -> list[tuple[str, str]]:
    return [
        (p.name, q) for p in default_usecases() for ex in p.example_queries for q in (ex.en, ex.ja)
    ]


def _scalar_fields(flts: Sequence[RangeFilter]) -> set[str]:
    return {f.field for f in flts if f.field not in LIST_FILTERABLE_FIELDS}


@pytest.mark.parametrize(("name", "query"), _queries())
def test_repository_preset_examples_hold_the_effective_filters(
    reference_orch: SearchOrchestrator, name: str, query: str
) -> None:
    preset = default_usecases().get(name)
    resp = reference_orch.search_request(SearchRequest(text=query, usecase=name))
    assert resp.candidates, f"{name}: {query!r} returned no hit on the fixture corpus"
    assert f"usecase applied: {name}" in resp.notes
    if preset.ranking_profile is not None:
        assert resp.ranking_profile is preset.ranking_profile
    flts = resp.plan.hard_filters
    query_fields = _scalar_fields(default_router().route(query).hard_filters)
    # the effective default filters: the preset's tier, then the final profile's tier, each
    # present unless a higher tier already filters on that scalar field
    profile_defaults = reference_orch.profiles.get(resp.ranking_profile).default_filters
    higher = set(query_fields)
    for tier in (preset.default_filters, profile_defaults):
        for f in tier:
            if f.field in LIST_FILTERABLE_FIELDS or f.field not in higher:
                assert f in flts, f"{name}: default {f} missing from the plan"
        higher |= _scalar_fields(tier)
    for c in resp.candidates:
        for f in flts:
            assert holds(c.segment, f), f"{name}: {c.segment_id} breaks {f}"
    counts = _episodes(resp)
    assert preset.max_per_episode is not None
    assert max(counts.values()) <= preset.max_per_episode
    assert preset.top_k is not None and len(resp.candidates) <= preset.top_k


def test_repository_preset_filters_and_caps_do_work(reference_orch: SearchOrchestrator) -> None:
    # qa_failure_triage adds task_success=false to a query that does not ask for it
    text = "shelf placement"
    plain = reference_orch.search_request(SearchRequest(text=text, top_k=50))
    triage = reference_orch.search_request(
        SearchRequest(text=text, usecase="qa_failure_triage", top_k=50)
    )
    assert any(c.segment.params.task_success for c in plain.candidates)
    assert triage.candidates
    assert not any(c.segment.params.task_success for c in triage.candidates)
    # the caps had work on the examples: some candidate was skipped for its full episode
    capped = 0
    for name, query in _queries():
        resp = reference_orch.search_request(SearchRequest(text=query, usecase=name))
        capped += sum(1 for s in resp.suppressed if s.reason == "episode_cap")
    assert capped > 0
    # controller_debug allows two per episode where the plain query shows more
    q = "slip while lifting a heavy object"
    plain = reference_orch.search_request(SearchRequest(text=q, top_k=50))
    debug = reference_orch.search_request(SearchRequest(text=q, usecase="controller_debug"))
    assert max(_episodes(plain).values()) > 2
    assert max(_episodes(debug).values()) == 2
