"""Variation search through ``SearchOrchestrator`` (ADR-0021 D-9, D-12 G6-4; P6-C5).

* family probes on a reference (brute-force, exact-filter) backend over the Phase 6 fixture
  corpus (twin, friction sweep, mass, shape sweep, style-like keep-only, outcome): every hit
  equals the seed on each keep axis, differs on each vary axis, satisfies the outcome relation,
  is never the seed segment and, with ``exclude_same_episode``, never from the seed's episode;
  every probe has a hit; identical calls give identical lists;
* the ``device_recall`` preset and the per-field precedence (query parameter > preset > none);
* keep filters are a plan tier (every leg, logged plan) but never ``param_targets``; a vary-only
  request reranks and logs exactly what the plain request does (scripted backend);
* the default variation is byte-identical to the plain similar search;
* errors: ``seed_has_no_object``, ``variation_conflicts_filter``, invalid combinations.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from robosearch.schemas import (
    OutcomeRelation,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    SegmentDocument,
    UseCaseExample,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.orchestrator import (
    SearchOrchestrator,
    SearchResponse,
    SeedHasNoObjectError,
    VariationConflictsFilterError,
)
from robosearch.search.usecases import UnknownUseCaseError, UseCaseRegistry, default_usecases
from robosearch.search.variation import axis_value, keep_filter
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.p6_fixtures import P6Episode, make_p6_segment, p6_corpus, p6_episodes
from tests.unit.search.test_orchestrator_shaping import (
    DisplayRankReranker,
    corpus_docs,
    response_record,
    scripted_backend,
)
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    contract_manifest,
    make_backend,
    make_orchestrator,
)
from tests.unit.search.test_orchestrator_usecase import holds

K = VariationAxis
_EXAMPLES = (UseCaseExample(en="a", ja="あ"), UseCaseExample(en="b", ja="い"))
NO_OBJECT_EPISODE = P6Episode(number=70, entities_override=("table_top",), n_segments=1)


def _ep(number: int) -> P6Episode:
    return next(e for e in p6_episodes() if e.number == number)


def _seed(number: int, index: int = 0) -> SegmentDocument:
    return make_p6_segment(_ep(number), index)


@pytest.fixture(scope="module")
def reference_backend() -> ReferenceIndexBackend:
    backend = ReferenceIndexBackend(None, contract_manifest())
    report = backend.feed((*p6_corpus(), make_p6_segment(NO_OBJECT_EPISODE, 0)))
    assert report.n_failed == 0
    return backend


@pytest.fixture(scope="module")
def reference_orch(reference_backend: ReferenceIndexBackend) -> Iterator[SearchOrchestrator]:
    with SearchOrchestrator(reference_backend, query_id_factory=lambda: "q-variation") as orch:
        yield orch


def _hit_docs(r: SearchResponse) -> list[SegmentDocument]:
    return [c.segment for c in r.candidates]


def check_variation(
    r: SearchResponse,
    seed: SegmentDocument,
    variation: VariationRequest,
    *,
    exclude_same_episode: bool,
) -> None:
    """The G6-4 assertions on one response."""
    assert r.candidates, "the probe returned no hit"
    for doc in _hit_docs(r):
        assert doc.segment_id != seed.segment_id
        if exclude_same_episode:
            assert doc.episode_id != seed.episode_id
        for axis in variation.keep:
            assert axis_value(doc, axis) == axis_value(seed, axis), (axis, doc.segment_id)
        for axis in variation.vary:
            assert axis_value(doc, axis) is not None
            assert axis_value(doc, axis) != axis_value(seed, axis), (axis, doc.segment_id)
        if variation.outcome is OutcomeRelation.same:
            assert doc.params.task_success == seed.params.task_success
        elif variation.outcome is OutcomeRelation.opposite:
            assert doc.params.task_success != seed.params.task_success
        for f in r.plan.hard_filters:
            assert holds(doc, f)


@dataclass(frozen=True)
class Probe:
    name: str
    seed: int  # fixture episode number
    variation: VariationRequest


PROBES = (
    Probe("twin", 20, VariationRequest(keep=(K.task_type, K.object_entity), vary=(K.robot_model,))),
    Probe(
        "friction",
        30,
        VariationRequest(
            keep=(K.robot_model, K.task_type, K.object_entity), vary=(K.friction_bin,)
        ),
    ),
    Probe("mass", 0, VariationRequest(keep=(K.robot_model, K.task_type), vary=(K.mass_bin,))),
    Probe(
        "shape", 40, VariationRequest(keep=(K.robot_model, K.task_type), vary=(K.object_entity,))
    ),
    Probe("style", 40, VariationRequest(keep=(K.robot_model, K.task_type, K.object_entity))),
    Probe(
        "opposite",
        30,
        VariationRequest(
            keep=(K.robot_model, K.task_type, K.object_entity), outcome=OutcomeRelation.opposite
        ),
    ),
    Probe("same", 31, VariationRequest(keep=(K.task_type,), outcome=OutcomeRelation.same)),
    Probe("keep_bins", 31, VariationRequest(keep=(K.friction_bin, K.mass_bin))),
    Probe("vary_all", 0, VariationRequest(vary=tuple(a for a in K if a is not K.task_success))),
)


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p.name)
@pytest.mark.parametrize("exclude", [False, True])
def test_family_probes(reference_orch: SearchOrchestrator, probe: Probe, exclude: bool) -> None:
    seed = _seed(probe.seed)
    shaping = ResultShaping(exclude_same_episode=exclude)

    def call() -> SearchResponse:
        return reference_orch.similar_to_segment(
            seed.segment_id, top_k=50, shaping=shaping, variation=probe.variation
        )

    r = call()
    check_variation(r, seed, probe.variation, exclude_same_episode=exclude)
    again = call()
    assert again.displayed_ids == r.displayed_ids
    assert again.scores == r.scores
    assert response_record(again) == response_record(r)
    assert any(n.startswith("variation: ") for n in r.notes)
    assert any(n.startswith("variation seed: ") for n in r.notes)


def test_vary_axes_really_hide_candidates(
    reference_orch: SearchOrchestrator, reference_backend: ReferenceIndexBackend
) -> None:
    seed = _seed(40)
    plain = reference_orch.similar_to_segment(seed.segment_id, top_k=100)
    vr = VariationRequest(keep=(K.robot_model, K.task_type), vary=(K.object_entity,))
    varied = reference_orch.similar_to_segment(seed.segment_id, top_k=100, variation=vr)
    # candidates kept by the keep filters but equal to the seed's object (or without one) are
    # hidden by the vary predicate
    hidden = {s.segment_id for s in varied.suppressed if s.reason == "vary_axis"}
    assert hidden
    for sid in hidden:
        (doc,) = reference_backend.fetch([sid])
        assert axis_value(doc, K.object_entity) in ("object_box", None)  # same or none
    assert set(plain.displayed_ids) != set(varied.displayed_ids)


def test_keep_bins_filter_the_bin_interval(reference_orch: SearchOrchestrator) -> None:
    seed = _seed(31)  # friction 0.7 (mid bin), mass 0.3 (medium bin)
    r = reference_orch.similar_to_segment(
        seed.segment_id, top_k=100, variation=VariationRequest(keep=(K.friction_bin,))
    )
    assert r.candidates
    for doc in _hit_docs(r):
        assert 0.5 <= doc.params.surface_friction < 1.0


# --------------------------------------------------------------------------- presets


def test_device_recall_preset(reference_orch: SearchOrchestrator) -> None:
    preset = default_usecases().get("device_recall")
    assert preset.keep == (K.robot_model, K.task_type)
    for number in (0, 20, 30, 40, 51):  # seeds with a same-robot same-task peer episode
        seed = _seed(number)
        r = reference_orch.similar_request(seed.segment_id, usecase="device_recall")
        check_variation(r, seed, VariationRequest(keep=preset.keep), exclude_same_episode=True)
        assert r.ranking_profile is RankingProfile.sim_config_match
        assert len(r.candidates) <= 10
        counts = Counter(d.episode_id for d in _hit_docs(r))
        assert max(counts.values()) == 1
        assert "usecase applied: device_recall" in r.notes
        assert "variation: keep=['robot_model', 'task_type'], vary=[], outcome=any" in r.notes
        assert not any("ignored" in n for n in r.notes)
        again = reference_orch.similar_request(seed.segment_id, usecase="device_recall")
        assert response_record(again) == response_record(r)


def test_query_parameters_override_the_preset_per_field(
    reference_orch: SearchOrchestrator,
) -> None:
    seed = _seed(20)  # franka twin; ep 21 is the ur5e twin
    preset = reference_orch.similar_request(seed.segment_id, usecase="device_recall", top_k=50)
    assert all(d.params.robot_model == "franka_panda" for d in _hit_docs(preset))
    # an empty keep is given and means "none": the preset's keep is off
    no_keep = reference_orch.similar_request(
        seed.segment_id, usecase="device_recall", keep=[], top_k=50
    )
    assert not any(n.startswith("variation") for n in no_keep.notes)
    assert {d.params.robot_model for d in _hit_docs(no_keep)} == {"franka_panda", "ur5e_2f85"}
    # keep and vary given (strings accepted), the shaping still from the preset
    vary = reference_orch.similar_request(
        seed.segment_id, usecase="device_recall", keep=["task_type"], vary=["robot_model"]
    )
    check_variation(
        vary,
        seed,
        VariationRequest(keep=(K.task_type,), vary=(K.robot_model,)),
        exclude_same_episode=True,
    )
    # outcome given on top of the preset's keep
    opp = reference_orch.similar_request(
        seed.segment_id, usecase="device_recall", outcome="opposite"
    )
    assert seed.params.task_success
    assert RangeFilter(field="params.task_success", eq=False) in opp.plan.hard_filters
    assert RangeFilter(field="params.robot_model", eq="franka_panda") in opp.plan.hard_filters
    assert not any(d.params.task_success for d in _hit_docs(opp))
    # a request vary overlapping the preset's keep breaks the VariationRequest rules
    with pytest.raises(ValueError, match="both kept and varied"):
        reference_orch.similar_request(
            seed.segment_id, usecase="device_recall", vary=["robot_model"]
        )
    # the request's shaping, profile and top_k win over the preset's
    given = reference_orch.similar_request(
        seed.segment_id,
        usecase="device_recall",
        exclude_same_episode=False,
        max_per_episode=3,
        profile="scene_discovery",
        top_k=4,
    )
    assert given.ranking_profile is RankingProfile.scene_discovery
    assert len(given.candidates) <= 4
    assert "result shaping: max_per_episode=3, exclude_same_episode=false" in given.notes


def test_similar_to_segment_applies_the_preset_variation_when_not_given(
    reference_orch: SearchOrchestrator,
) -> None:
    preset = default_usecases().get("device_recall")
    seed = _seed(3)
    r = reference_orch.similar_to_segment(seed.segment_id, top_k=50, usecase=preset)
    check_variation(r, seed, VariationRequest(keep=preset.keep), exclude_same_episode=False)
    off = reference_orch.similar_to_segment(
        seed.segment_id, top_k=50, usecase=preset, variation=VariationRequest()
    )
    assert not any(n.startswith("variation") for n in off.notes)
    assert not any("ignored" in n for n in off.notes)
    assert len(off.candidates) > len(r.candidates)


def test_unknown_usecase_and_axis(reference_orch: SearchOrchestrator) -> None:
    seed = _seed(3).segment_id
    with pytest.raises(UnknownUseCaseError):
        reference_orch.similar_request(seed, usecase="no_such_preset")
    with pytest.raises(ValueError):
        reference_orch.similar_request(seed, keep=["colour"])
    with pytest.raises(ValueError):
        reference_orch.similar_request(seed, outcome="sideways")
    with pytest.raises(ValueError, match="already constrains task_success"):
        reference_orch.similar_request(seed, keep=["task_success"], outcome="same")


# --------------------------------------------------------------------------- errors


def test_seed_without_object(reference_orch: SearchOrchestrator) -> None:
    seed = make_p6_segment(NO_OBJECT_EPISODE, 0).segment_id
    for kw in ({"keep": ["object"]}, {"vary": ["object"]}):
        with pytest.raises(SeedHasNoObjectError) as info:
            reference_orch.similar_request(seed, **kw)  # pyright: ignore[reportArgumentType]
        assert info.value.code == "seed_has_no_object"
    # other axes work on such a seed
    r = reference_orch.similar_request(seed, keep=["robot_model"])
    assert all(d.params.robot_model == "franka_panda" for d in _hit_docs(r))


def test_keep_conflicting_with_a_request_filter(reference_orch: SearchOrchestrator) -> None:
    seed = _seed(3).segment_id
    robot = RangeFilter(field="params.robot_model", eq="franka_panda")
    with pytest.raises(VariationConflictsFilterError) as info:
        reference_orch.similar_request(seed, keep=["robot_model"], filters=[robot])
    assert info.value.fields == ("params.robot_model",)
    assert info.value.code == "variation_conflicts_filter"
    success = RangeFilter(field="params.task_success", eq=True)
    with pytest.raises(VariationConflictsFilterError):
        reference_orch.similar_request(seed, outcome="opposite", filters=[success])
    # a list-field request filter is ANDed with the object keep filter
    table = RangeFilter(field="mjcf_entities", eq="table_top")
    r = reference_orch.similar_request(seed, keep=["object"], filters=[table])
    obj = RangeFilter(field="mjcf_entities", eq=str(axis_value(_seed(3), K.object_entity)))
    assert table in r.plan.hard_filters and obj in r.plan.hard_filters
    # a vary axis is a display filter, not a hard filter: no conflict
    reference_orch.similar_request(seed, vary=["robot_model"], filters=[robot])


# --------------------------------------------------------------------------- tiers and logging


def _orch(backend: FakeBackend, registry: UseCaseRegistry | None = None) -> SearchOrchestrator:
    return SearchOrchestrator(backend, usecases=registry, query_id_factory=lambda: "q-tier")


def _seed_id() -> str:
    return make_p6_segment(p6_episodes()[3], 4).segment_id  # the shaping tests' seed


def test_keep_filters_are_a_plan_tier_but_never_param_targets() -> None:
    backend = scripted_backend()
    vr = VariationRequest(keep=(K.robot_model, K.object_entity, K.mass_bin))
    with _orch(backend) as orch:
        plain = orch.similar_to_segment(_seed_id(), top_k=20)
        n_plain = len(backend.requests)
        varied = orch.similar_to_segment(_seed_id(), top_k=20, variation=vr)
    seed = make_p6_segment(p6_episodes()[3], 4)
    keeps = tuple(keep_filter(seed, a) for a in vr.keep)
    assert varied.plan.hard_filters[: len(keeps)] == keeps
    assert varied.context.plan.hard_filters == varied.plan.hard_filters  # logged
    assert varied.context.param_targets == plain.context.param_targets
    for rr in backend.requests[n_plain:]:  # every recall leg carries them
        assert rr.plan.hard_filters == varied.plan.hard_filters


def test_keep_tier_overrides_preset_and_profile_defaults() -> None:
    preset = UseCasePreset(
        name="robot_default",
        description="a preset default on a keep field",
        default_filters=(RangeFilter(field="params.robot_model", eq="ur5e_2f85"),),
        example_queries=_EXAMPLES,
    )
    seed = make_p6_segment(p6_episodes()[0], 0)  # franka, success
    backend = make_backend(corpus_docs())
    with _orch(backend, UseCaseRegistry.of([preset])) as orch:
        r = orch.similar_to_segment(
            seed.segment_id,
            usecase=preset,
            profile=RankingProfile.training_data_mining,  # default task_success eq true
            variation=VariationRequest(keep=(K.robot_model,), outcome=OutcomeRelation.opposite),
        )
    flts = r.plan.hard_filters
    assert RangeFilter(field="params.robot_model", eq="franka_panda") in flts
    assert RangeFilter(field="params.robot_model", eq="ur5e_2f85") not in flts
    assert RangeFilter(field="params.task_success", eq=False) in flts
    assert RangeFilter(field="params.task_success", eq=True) not in flts
    assert RangeFilter(field="params.physics_stability_score", gte=0.8) in flts
    assert "usecase default_filters overridden by the variation: ['params.robot_model']" in r.notes
    assert "default_filters overridden by the variation: ['params.task_success']" in r.notes
    assert not any("overridden by the query" in n for n in r.notes)


def test_vary_only_reranks_and_logs_like_the_plain_search() -> None:
    def run(variation: VariationRequest | None) -> tuple[SearchResponse, DisplayRankReranker]:
        rr = DisplayRankReranker()
        with make_orchestrator(scripted_backend(), reranker=rr) as orch:
            resp = orch.similar_to_segment(
                _seed_id(), top_k=1000, query_id="q-vary", variation=variation
            )
        return resp, rr

    plain, plain_rr = run(None)
    vr = VariationRequest(vary=(K.robot_model, K.friction_bin))
    varied, varied_rr = run(vr)
    seed = make_p6_segment(p6_episodes()[3], 4)
    assert varied_rr.reranked == plain_rr.reranked  # same candidates, same features
    assert varied.rank_pre_postprocess == plain.rank_pre_postprocess
    assert varied.context.plan == plain.context.plan
    assert varied.model_version == plain.model_version
    hidden = {s.segment_id for s in varied.suppressed if s.reason == "vary_axis"}
    assert hidden
    assert list(varied.displayed_ids) == [i for i in plain.displayed_ids if i not in hidden]
    assert varied_rr.finalized == [varied.displayed_ids]
    assert all(varied_rr.rank_displayed[sid] is None for sid in hidden)
    check_variation(varied, seed, vr, exclude_same_episode=False)


def test_vary_runs_after_nms_and_the_seed_episode_exclusion() -> None:
    vr = VariationRequest(vary=(K.robot_model,))
    with make_orchestrator(scripted_backend()) as orch:
        r = orch.similar_to_segment(
            _seed_id(),
            top_k=1000,
            shaping=ResultShaping(exclude_same_episode=True, max_per_episode=1),
            variation=vr,
        )
    reasons = [s.reason for s in r.suppressed]
    seed_episode = p6_episodes()[3].episode_id
    # stages in order: NMS drops, then display-filter drops, then selection drops
    display = {"same_episode", "vary_axis"}
    pos = {
        stage: [i for i, reason in enumerate(reasons) if reason in names]
        for stage, names in (
            ("nms", {"nms_overlap"}),
            ("display", display),
            ("select", {"episode_cap", "top_k"}),
        )
    }
    assert pos["nms"] and pos["display"] and pos["select"]
    assert max(pos["nms"]) < min(pos["display"])
    assert max(pos["display"]) < min(pos["select"])
    # the seed episode's NMS survivors are reported by the FIRST filter (same_episode), although
    # they equal the seed on the varied axis as well
    same = {s.segment_id for s in r.suppressed if s.reason == "same_episode"}
    assert same
    assert {sid.split(":")[0] for sid in same} == {seed_episode}
    for s in r.suppressed:
        if s.reason == "vary_axis":
            assert not s.segment_id.startswith(seed_episode)
    assert len({c.segment.episode_id for c in r.candidates}) == len(r.candidates)


# --------------------------------------------------------------------------- byte identity


def test_default_variation_is_the_plain_similar_search() -> None:
    def run(**kw: object) -> SearchResponse:
        with make_orchestrator(scripted_backend()) as orch:
            return orch.similar_to_segment(_seed_id(), top_k=30, query_id="q-sim", **kw)  # pyright: ignore[reportArgumentType]

    plain = response_record(run())
    assert response_record(run(variation=VariationRequest())) == plain
    assert response_record(run(variation=None)) == plain
    with make_orchestrator(scripted_backend()) as orch:
        via_request = orch.similar_request(_seed_id(), top_k=30, query_id="q-sim")
    assert response_record(via_request) == plain


def test_default_variation_on_the_reference_backend(reference_orch: SearchOrchestrator) -> None:
    for number in (0, 20, 50):
        sid = _seed(number).segment_id
        plain = reference_orch.similar_to_segment(sid, top_k=30)
        default = reference_orch.similar_to_segment(sid, top_k=30, variation=VariationRequest())
        assert response_record(default) == response_record(plain)
        assert all(not n.startswith("variation") for n in plain.notes)


def test_search_by_example_still_notes_a_preset_variation_as_ignored() -> None:
    preset = default_usecases().get("device_recall")
    with make_orchestrator(scripted_backend()) as orch:
        r = orch.search(example_segment_id=_seed_id(), filters=(), usecase=preset)
    assert any(n.startswith("usecase keep/vary/outcome ignored") for n in r.notes)
    assert not any(n.startswith("variation") for n in r.notes)
