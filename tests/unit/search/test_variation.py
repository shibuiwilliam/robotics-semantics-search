"""Axis -> filter / predicate mapping of the variation search (``search/variation.py``;
ADR-0021 D-9, P6-C5). Pure functions over the Phase 6 fixture documents (``tests.p6_fixtures``).

The central property: for every seed and every axis, a candidate satisfies the keep filter
(by the exact-filter oracle) iff it equals the seed on that axis, and passes the vary predicate
iff it differs (``object`` also needs a defined entity on the candidate).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    FRICTION_BIN_EDGES,
    MASS_BIN_EDGES_KG,
    CandidatePayload,
    OutcomeRelation,
    RangeFilter,
    SegmentDocument,
    VariationAxis,
    VariationRequest,
    object_entity,
    value_bin,
)
from robosearch.search.postprocess import postprocess_detailed
from robosearch.search.variation import (
    AXIS_FIELD,
    NO_VARIATION,
    SeedHasNoObjectError,
    VariationConflictsFilterError,
    VariationError,
    axis_value,
    check_conflicts,
    describe_variation,
    keep_filter,
    plan_variation,
    vary_filter,
)
from tests.p6_fixtures import P6Episode, make_p6_segment, p6_episodes
from tests.unit.search.test_orchestrator_usecase import holds

AXES = tuple(VariationAxis)


def _seg(number: int = 900, **kw: Any) -> SegmentDocument:
    return make_p6_segment(P6Episode(number=number, **kw))


def _cand(doc: SegmentDocument) -> CandidatePayload:
    return CandidatePayload(segment=doc, rrf_score=0.0)


def _first_segments() -> list[SegmentDocument]:
    return [make_p6_segment(ep, 0) for ep in p6_episodes()]


NO_OBJECT = _seg(number=901, entities_override=("table_top",))


# --------------------------------------------------------------------------- seed values


def test_axis_values_of_a_seed() -> None:
    doc = _seg(
        robot_model="ur5e_2f85",
        task_type="push_slide",
        shape="capsule",
        task_success=False,
        surface_friction=1.2,
        object_mass_kg=0.08,
    )
    assert axis_value(doc, VariationAxis.robot_model) == "ur5e_2f85"
    assert axis_value(doc, VariationAxis.task_type) == "push_slide"
    assert axis_value(doc, VariationAxis.object_entity) == "object_capsule"
    assert axis_value(doc, VariationAxis.task_success) is False
    assert axis_value(doc, VariationAxis.friction_bin) == 2
    assert axis_value(doc, VariationAxis.mass_bin) == 0
    assert axis_value(NO_OBJECT, VariationAxis.object_entity) is None


def test_every_axis_maps_to_a_filterable_field() -> None:
    assert set(AXIS_FIELD) == set(VariationAxis)
    assert all(AXIS_FIELD[axis] in ALL_FILTERABLE_FIELDS for axis in AXES)


# --------------------------------------------------------------------------- keep filters


def test_keep_filters_are_exact_equalities() -> None:
    doc = _seg(robot_model="ur5e_2f85", task_type="stack", n_stack_base=1, task_success=False)
    assert keep_filter(doc, VariationAxis.robot_model) == RangeFilter(
        field="params.robot_model", eq="ur5e_2f85"
    )
    assert keep_filter(doc, VariationAxis.task_type) == RangeFilter(
        field="params.task_type", eq="stack"
    )
    assert keep_filter(doc, VariationAxis.object_entity) == RangeFilter(
        field="mjcf_entities", eq="object_box"
    )
    assert keep_filter(doc, VariationAxis.task_success) == RangeFilter(
        field="params.task_success", eq=False
    )


@pytest.mark.parametrize(
    ("axis", "field", "edges", "value", "gte", "lte"),
    [
        (VariationAxis.friction_bin, "params.surface_friction", FRICTION_BIN_EDGES, 0.3, None, 0.5),
        (VariationAxis.friction_bin, "params.surface_friction", FRICTION_BIN_EDGES, 0.5, 0.5, 1.0),
        (VariationAxis.friction_bin, "params.surface_friction", FRICTION_BIN_EDGES, 0.7, 0.5, 1.0),
        (VariationAxis.friction_bin, "params.surface_friction", FRICTION_BIN_EDGES, 1.0, 1.0, None),
        (VariationAxis.mass_bin, "params.object_mass_kg", MASS_BIN_EDGES_KG, 0.08, None, 0.1),
        (VariationAxis.mass_bin, "params.object_mass_kg", MASS_BIN_EDGES_KG, 0.3, 0.1, 0.65),
        (VariationAxis.mass_bin, "params.object_mass_kg", MASS_BIN_EDGES_KG, 1.0, 0.65, None),
    ],
)
def test_keep_bin_filter_is_the_bin_interval(
    axis: VariationAxis,
    field: str,
    edges: tuple[float, float],
    value: float,
    gte: float | None,
    lte: float | None,
) -> None:
    key = "surface_friction" if axis is VariationAxis.friction_bin else "object_mass_kg"
    params: dict[str, Any] = {key: value}
    seed = _seg(**params)
    f = keep_filter(seed, axis)
    assert f.field == field
    assert f.gte == gte
    # the upper edge is exclusive: lte is the largest float below it
    assert f.lte == (None if lte is None else math.nextafter(lte, -math.inf))
    assert f.eq is None and f.in_ is None
    assert holds(seed, f)
    # exactly the bin: the edge itself belongs to the upper bin, the float below to the lower
    for e in edges:
        for probe in (math.nextafter(e, -math.inf), e):
            doc = _seg(number=902, **{key: probe})
            assert holds(doc, f) == (value_bin(probe, edges) == value_bin(value, edges))


@pytest.mark.parametrize("axis", AXES)
def test_keep_filter_holds_iff_the_axis_value_equals_the_seed(axis: VariationAxis) -> None:
    docs = _first_segments()
    for seed in docs:
        f = keep_filter(seed, axis)
        want = axis_value(seed, axis)
        for doc in docs:
            assert holds(doc, f) == (axis_value(doc, axis) == want), (seed.segment_id, doc)


# --------------------------------------------------------------------------- vary predicates


@pytest.mark.parametrize("axis", AXES)
def test_vary_predicate_keeps_iff_the_axis_value_differs(axis: VariationAxis) -> None:
    docs = [*_first_segments(), NO_OBJECT]
    for seed in docs[:-1]:
        flt = vary_filter(seed, axis)
        assert flt.reason == "vary_axis"
        want = axis_value(seed, axis)
        for doc in docs:
            got = axis_value(doc, axis)
            expected = got != want and (axis is not VariationAxis.object_entity or got is not None)
            assert flt.keep(_cand(doc)) is expected


def test_vary_object_drops_a_candidate_without_an_object() -> None:
    seed = _seg(shape="sphere")
    assert not vary_filter(seed, VariationAxis.object_entity).keep(_cand(NO_OBJECT))
    assert vary_filter(seed, VariationAxis.object_entity).keep(_cand(_seg(number=903)))


@pytest.mark.parametrize("make", [keep_filter, vary_filter])
def test_object_axis_needs_a_seed_object(
    make: Callable[[SegmentDocument, VariationAxis], object],
) -> None:
    with pytest.raises(SeedHasNoObjectError) as info:
        make(NO_OBJECT, VariationAxis.object_entity)
    assert info.value.code == "seed_has_no_object"
    assert isinstance(info.value, VariationError)
    assert isinstance(info.value, ValueError)
    assert info.value.segment_id == NO_OBJECT.segment_id
    for vr in (
        VariationRequest(keep=(VariationAxis.object_entity,)),
        VariationRequest(vary=(VariationAxis.object_entity,)),
    ):
        with pytest.raises(SeedHasNoObjectError):
            plan_variation(NO_OBJECT, vr)
    # other axes work on such a seed
    plan_variation(NO_OBJECT, VariationRequest(keep=(VariationAxis.robot_model,)))


# --------------------------------------------------------------------------- plans


def test_default_variation_is_an_empty_plan() -> None:
    plan = plan_variation(_seg(), NO_VARIATION)
    assert plan.hard_filters == ()
    assert plan.display_filters == ()
    assert plan.notes == ()
    assert plan_variation(NO_OBJECT, VariationRequest()) == plan


def test_plan_maps_keep_to_filters_and_vary_to_predicates() -> None:
    seed = _seg(surface_friction=0.7, task_success=True)
    vr = VariationRequest(
        keep=(VariationAxis.task_type, VariationAxis.object_entity, VariationAxis.friction_bin),
        vary=(VariationAxis.robot_model, VariationAxis.task_success, VariationAxis.mass_bin),
    )
    plan = plan_variation(seed, vr)
    assert plan.hard_filters == (
        keep_filter(seed, VariationAxis.task_type),
        keep_filter(seed, VariationAxis.object_entity),
        keep_filter(seed, VariationAxis.friction_bin),
        RangeFilter(field="params.task_success", eq=False),  # vary task_success: exact filter
    )
    assert [f.reason for f in plan.display_filters] == ["vary_axis", "vary_axis"]
    assert plan.notes == (
        "variation: keep=['task_type', 'object', 'friction_bin'], "
        "vary=['robot_model', 'task_success', 'mass_bin'], outcome=any",
        "variation seed: task_type=pick_and_place, object=object_box, friction_bin=1, "
        "robot_model=franka_panda, task_success=true, mass_bin=1",
    )


@pytest.mark.parametrize("success", [True, False])
def test_outcome_relations(success: bool) -> None:
    seed = _seg(task_success=success)
    same = plan_variation(seed, VariationRequest(outcome=OutcomeRelation.same))
    assert same.hard_filters == (RangeFilter(field="params.task_success", eq=success),)
    assert same.display_filters == ()
    opposite = plan_variation(seed, VariationRequest(outcome=OutcomeRelation.opposite))
    assert opposite.hard_filters == (RangeFilter(field="params.task_success", eq=not success),)
    assert opposite.display_filters == ()
    assert f"task_success={str(success).lower()}" in same.notes[1]
    # outcome=same is keep=task_success; outcome=opposite is vary=task_success
    assert (
        plan_variation(seed, VariationRequest(keep=(VariationAxis.task_success,))).hard_filters
        == same.hard_filters
    )
    assert (
        plan_variation(seed, VariationRequest(vary=(VariationAxis.task_success,))).hard_filters
        == opposite.hard_filters
    )


def test_describe_variation() -> None:
    vr = VariationRequest(
        keep=(VariationAxis.robot_model,),
        vary=(VariationAxis.mass_bin,),
        outcome=OutcomeRelation.opposite,
    )
    assert describe_variation(vr) == "keep=['robot_model'], vary=['mass_bin'], outcome=opposite"


# --------------------------------------------------------------------------- conflicts


def test_keep_on_a_requested_scalar_field_conflicts() -> None:
    seed = _seg()
    plan = plan_variation(
        seed,
        VariationRequest(
            keep=(VariationAxis.robot_model, VariationAxis.object_entity, VariationAxis.mass_bin)
        ),
    )
    check_conflicts(plan, ())
    check_conflicts(plan, (RangeFilter(field="params.task_type", eq="stack"),))
    # list-field filters are ANDed, never a conflict
    check_conflicts(plan, (RangeFilter(field="mjcf_entities", eq="table_top"),))
    with pytest.raises(VariationConflictsFilterError) as info:
        check_conflicts(
            plan,
            (
                RangeFilter(field="params.object_mass_kg", gte=0.2),
                RangeFilter(field="params.robot_model", eq="franka_panda"),
            ),
        )
    assert info.value.fields == ("params.robot_model", "params.object_mass_kg")
    assert info.value.code == "variation_conflicts_filter"
    assert isinstance(info.value, ValueError)


def test_varied_outcome_conflicts_with_a_requested_task_success() -> None:
    plan = plan_variation(_seg(), VariationRequest(outcome=OutcomeRelation.opposite))
    with pytest.raises(VariationConflictsFilterError):
        check_conflicts(plan, (RangeFilter(field="params.task_success", eq=False),))
    # a vary display axis is not a hard filter: no conflict
    vary_robot = plan_variation(_seg(), VariationRequest(vary=(VariationAxis.robot_model,)))
    check_conflicts(vary_robot, (RangeFilter(field="params.robot_model", eq="ur5e_2f85"),))


# --------------------------------------------------------------------------- postprocess hook


def test_vary_axis_is_a_suppression_reason() -> None:
    seed = _seg(robot_model="franka_panda")
    same = make_p6_segment(P6Episode(number=904), 0)
    other = make_p6_segment(P6Episode(number=905, robot_model="ur5e_2f85"), 0)
    res = postprocess_detailed(
        [_cand(same), _cand(other)],
        k=10,
        display_filters=[vary_filter(seed, VariationAxis.robot_model)],
    )
    assert res.displayed_ids == (other.segment_id,)
    assert [(s.segment_id, s.reason) for s in res.suppressed] == [(same.segment_id, "vary_axis")]


def test_object_entity_helper_agrees_with_the_fixture_entities() -> None:
    for seed in _first_segments():
        assert axis_value(seed, VariationAxis.object_entity) == object_entity(seed.mjcf_entities)
