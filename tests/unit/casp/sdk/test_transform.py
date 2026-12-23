"""``group_by``, ``table``, aggregates, ``where``, ``sort``, ``take``, ``dedupe``, ``union``."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest

from robosearch.casp.sdk import (
    Aggregate,
    EpisodeSet,
    Groups,
    Provenance,
    SdkError,
    SegmentSet,
    Table,
)
from robosearch.schemas import EpisodeRecord
from tests.unit.casp.sdk._fakes import (
    World,
    build_ctx,
    make_payload,
    make_segment_doc,
    make_world,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


@pytest.fixture(scope="module")
def ctx(world: World) -> dict[str, Any]:
    return build_ctx(world.env)


def cells(t: Table) -> list[tuple[Any, ...]]:
    return [tuple(r.values) for r in t]


# -------------------------------------------------------------------------------- group_by
def test_a_null_key_is_its_own_group_sorted_last(world: World, ctx: dict[str, Any]) -> None:
    groups = ctx["group_by"](ctx["episodes"](), ["material"])
    assert isinstance(groups, Groups) and groups.key_names == ("material",)
    table = ctx["table"](groups, n=ctx["count"]())
    expected = Counter(r.controller_params.get("material_class") for r in world.records)
    assert cells(table) == [
        ("metal", expected["metal"]),
        ("plastic", expected["plastic"]),
        (None, expected[None]),
    ]
    assert expected[None] > 0 and sum(n for _, n in cells(table)) == 72


def test_group_by_keeps_the_requested_names_and_resolves_aliases(ctx: dict[str, Any]) -> None:
    groups = ctx["group_by"](ctx["episodes"](), ["task_type", "target_object"])
    table = ctx["table"](groups, n=ctx["count"]())
    assert table.columns == ("task_type", "target_object", "n")
    by_shape = ctx["table"](ctx["group_by"](ctx["episodes"](), "shape"), n=ctx["count"]())
    assert by_shape.columns == ("shape", "n")
    same = ctx["table"](ctx["group_by"](ctx["episodes"](), "target_object"), n=ctx["count"]())
    assert cells(same) == cells(by_shape)


def test_group_by_matches_a_plain_group_by(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    table = ctx["table"](
        ctx["group_by"](eps, ["task_type", "robot_model", "style"]),
        n=ctx["count"](),
        failures=ctx["count_where"]("task_success", False),
        success_rate=ctx["rate"]("task_success"),
        mean_friction=ctx["mean"]("surface_friction"),
        median_duration_sec=ctx["median"]("duration_sec"),
    )
    buckets: dict[tuple[str, str, str], list[Any]] = {}
    for r in world.records:
        key = (r.task_type, r.robot_model, str(r.controller_params["controller_style"]))
        buckets.setdefault(key, []).append(r)
    expected: list[tuple[Any, ...]] = []
    for key in sorted(buckets):
        rs = buckets[key]
        expected.append(
            (
                *key,
                len(rs),
                sum(1 for r in rs if not r.task_success),
                sum(1 for r in rs if r.task_success) / len(rs),
                math.fsum(r.surface_friction for r in rs) / len(rs),
                statistics.median(r.duration_sec for r in rs),
            )
        )
    got = cells(table)
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert g[:4] == e[:4]
        assert all(abs(a - b) < 1e-12 for a, b in zip(g[4:], e[4:], strict=True))


def test_table_without_groups_aggregates_all_rows_and_empty_inputs_are_safe(
    ctx: dict[str, Any],
) -> None:
    eps = ctx["episodes"]()
    one = ctx["table"](eps, n=ctx["count"](), ok=ctx["rate"]("task_success"))
    assert len(one) == 1 and one[0].get("n") == 72
    none = ctx["episodes"](task_type="no_such_task")
    zero = ctx["table"](
        none, n=ctx["count"](), ok=ctx["rate"]("task_success"), m=ctx["mean"]("duration_sec")
    )
    assert cells(zero) == [(0, None, None)]
    grouped = ctx["table"](ctx["group_by"](none, ["task_type"]), n=ctx["count"]())
    assert len(grouped) == 0 and grouped.columns == ("task_type", "n")
    no_aggs = ctx["table"](ctx["group_by"](eps, ["task_type"]))
    assert cells(no_aggs) == [("pick_and_place",), ("push_slide",), ("stack",)]


def test_median_of_an_even_count_is_the_mean_of_the_middle_two(ctx: dict[str, Any]) -> None:
    subset = ctx["take"](ctx["sort"](ctx["episodes"](), "duration_sec"), 4)
    t = ctx["table"](subset, med=ctx["median"]("duration_sec"), avg=ctx["mean"]("duration_sec"))
    durations = sorted(r.get("duration_sec") for r in subset)
    assert t[0].get("med") == (durations[1] + durations[2]) / 2
    assert abs(t[0].get("avg") - sum(durations) / 4) < 1e-12


def test_aggregate_errors_are_vocabulary_errors_with_hints(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    with pytest.raises(SdkError) as info:
        ctx["table"](eps, ok=ctx["rate"]("duration_sec"))
    assert info.value.code == "WrongFieldType" and "mean" in (info.value.hint or "")
    with pytest.raises(SdkError) as info:
        ctx["table"](eps, m=ctx["mean"]("task_success"))
    assert info.value.code == "WrongFieldType" and "rate" in (info.value.hint or "")
    with pytest.raises(SdkError) as info:
        ctx["table"](eps, m=ctx["mean"]("durationsec"))
    assert info.value.code == "UnknownField" and "duration_sec" in (info.value.hint or "")
    with pytest.raises(SdkError):
        ctx["table"](eps, n=5)
    with pytest.raises(SdkError):
        ctx["table"](ctx["group_by"](eps, ["task_type"]), task_type=ctx["count"]())
    with pytest.raises(SdkError):
        ctx["group_by"](eps, [])
    with pytest.raises(SdkError):
        ctx["group_by"](eps, ["task_type", "task_type"])
    with pytest.raises(SdkError):
        ctx["table"](5, n=ctx["count"]())


def test_direct_forms_of_the_aggregates(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    assert ctx["count"](eps) == 72
    assert ctx["count_where"](eps, "task_success", False) == sum(
        not r.task_success for r in world.records
    )
    assert ctx["count_where"](eps, "material", None) == sum(
        "material_class" not in r.controller_params for r in world.records
    )
    assert ctx["rate"](eps, "task_success") == sum(r.task_success for r in world.records) / 72
    assert (
        abs(
            ctx["mean"](eps, "surface_friction")
            - statistics.fmean(r.surface_friction for r in world.records)
        )
        < 1e-12
    )
    assert isinstance(ctx["count"](), Aggregate) and ctx["count"]().kind == "count"
    with pytest.raises(SdkError):
        ctx["count_where"]("task_success")
    with pytest.raises(SdkError):
        ctx["rate"](eps)


# ---------------------------------------------------------------------------------- where
def test_where_operators_equal_python_comparisons(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    fr = {r.episode_id: r.surface_friction for r in world.records}

    def got(**kw: Any) -> list[str]:
        out = ctx["where"](eps, **kw)
        assert isinstance(out, EpisodeSet)
        return list(out.ids)

    def exp(pred: Callable[[EpisodeRecord], bool]) -> list[str]:
        return [r.episode_id for r in world.records if pred(r)]

    assert got(surface_friction__gte=0.6) == [i for i, v in fr.items() if v >= 0.6]
    assert got(surface_friction__gt=0.6) == [i for i, v in fr.items() if v > 0.6]
    assert got(surface_friction__lte=0.5) == [i for i, v in fr.items() if v <= 0.5]
    assert got(surface_friction__lt=0.5) == [i for i, v in fr.items() if v < 0.5]
    assert (
        got(task_type__eq="stack")
        == got(task_type="stack")
        == exp(lambda r: r.task_type == "stack")
    )
    assert got(task_type__ne="stack") == exp(lambda r: r.task_type != "stack")
    assert got(task_type__in=["stack", "push_slide"]) == exp(
        lambda r: r.task_type != "pick_and_place"
    )
    assert got(task_success=True, surface_friction__gte=0.5) == exp(
        lambda r: r.task_success and r.surface_friction >= 0.5
    )
    assert got(material=None) == exp(lambda r: "material_class" not in r.controller_params)
    assert got(material__ne=None) == exp(lambda r: "material_class" in r.controller_params)
    assert got(material__gte="m") == exp(
        lambda r: str(r.controller_params.get("material_class", "")) >= "m"
    )
    assert got(target_object="box") == exp(lambda r: r.controller_params["target_object"] == "box")
    assert got(surface_friction__in=[]) == []


def test_where_over_a_table_and_threshold_idiom(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    cells_t = ctx["table"](
        ctx["group_by"](eps, ["task_type", "shape"]),
        n=ctx["count"](),
        failures=ctx["count_where"]("task_success", False),
    )
    sparse = ctx["where"](cells_t, failures__lt=5)
    assert isinstance(sparse, Table) and sparse.columns == cells_t.columns
    assert cells(sparse) == [c for c in cells(cells_t) if c[3] < 5]
    zero_ok = ctx["where"](cells_t, failures=0)
    assert all(r.get("failures") == 0 for r in zero_ok)


def test_where_errors_name_the_problem(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    with pytest.raises(SdkError) as info:
        ctx["where"](eps, surface_friction__gtee=0.5)
    assert info.value.code == "UnknownOperator" and "gte" in (info.value.hint or "")
    with pytest.raises(SdkError) as info:
        ctx["where"](eps, surfacefriction__gte=0.5)
    assert info.value.code == "UnknownField" and "surface_friction" in (info.value.hint or "")
    with pytest.raises(SdkError) as info:
        ctx["where"](eps, task_type__gte=5)
    assert info.value.code == "TypeMismatch"
    with pytest.raises(SdkError):
        ctx["where"](eps, surface_friction__gte=None)
    with pytest.raises(SdkError):
        ctx["where"](eps)
    with pytest.raises(SdkError):
        ctx["where"](eps, task_type__in="stack")
    with pytest.raises(SdkError):
        ctx["where"](eps, task_type=["stack"])
    with pytest.raises(SdkError):
        ctx["where"]([1, 2], x=1)


# ------------------------------------------------------------------------------------ sort
def test_sort_is_stable_nulls_last_and_tie_broken_by_episode_id(
    world: World, ctx: dict[str, Any]
) -> None:
    eps = ctx["episodes"]()
    by_friction = ctx["sort"](eps, "surface_friction")
    ref = sorted(world.records, key=lambda r: (r.surface_friction, r.episode_id))
    assert list(by_friction.ids) == [r.episode_id for r in ref]
    desc = ctx["sort"](eps, "surface_friction", descending=True)
    ref_desc = sorted(world.records, key=lambda r: -r.surface_friction)  # stable: ids ascending
    assert list(desc.ids) == [r.episode_id for r in ref_desc]
    by_material = ctx["sort"](eps, "material")
    materials = [r.get("material") for r in by_material]
    first_null = materials.index(None)
    assert all(m is None for m in materials[first_null:]) and materials[:first_null] == sorted(
        m for m in materials if m is not None
    )
    both = ctx["sort"](eps, ["robot_model", "surface_friction"], descending=True)
    ref_both = sorted(world.records, key=lambda r: r.episode_id)
    ref_both = sorted(ref_both, key=lambda r: r.surface_friction, reverse=True)
    ref_both = sorted(ref_both, key=lambda r: r.robot_model, reverse=True)
    assert list(both.ids) == [r.episode_id for r in ref_both]
    again = ctx["sort"](eps, "surface_friction")
    assert list(again.ids) == list(by_friction.ids)  # deterministic


def test_sort_a_table_keeps_row_order_of_ties_and_puts_nulls_last(ctx: dict[str, Any]) -> None:
    t = ctx["table"](ctx["group_by"](ctx["episodes"](), ["material"]), n=ctx["count"]())
    by_n = ctx["sort"](t, "n", descending=True)
    ns = [r.get("n") for r in by_n]
    assert ns == sorted(ns, reverse=True)
    by_material = ctx["sort"](t, "material", descending=True)
    assert [r.get("material") for r in by_material] == ["plastic", "metal", None]
    with pytest.raises(SdkError):
        ctx["sort"](t, "nothing")
    with pytest.raises(SdkError):
        ctx["sort"](t, "n", descending="yes")


# ------------------------------------------------------------------- take, dedupe, union
def test_take_dedupe_union(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    assert list(ctx["take"](eps, 5).ids) == [r.episode_id for r in world.records[:5]]
    assert len(ctx["take"](eps, 0)) == 0 and len(ctx["take"](eps, 10_000)) == 72
    with pytest.raises(SdkError):
        ctx["take"](eps, -1)
    with pytest.raises(SdkError):
        ctx["take"](eps, True)
    one_per_shape = ctx["dedupe"](eps, "shape")
    assert [r.get("shape") for r in one_per_shape] == ["box", "sphere", "cylinder"] or len(
        one_per_shape
    ) == 3
    one_per_pair = ctx["dedupe"](eps, ["task_type", "robot_model"])
    assert len(one_per_pair) == len({(r.task_type, r.robot_model) for r in world.records})
    a = ctx["episodes"](robot_model="franka_panda")
    b = ctx["episodes"](outcome="failure")
    u = ctx["union"](a, b)
    expected = [
        r.episode_id for r in world.records if r.robot_model == "franka_panda" or not r.task_success
    ]
    assert sorted(u.ids) == sorted(expected) and len(set(u.ids)) == len(u)
    assert list(u.ids)[: len(a)] == list(a.ids)  # operand order, later duplicates dropped
    assert ctx["union"](a) is a
    t1 = ctx["table"](ctx["group_by"](eps, ["task_type"]), n=ctx["count"]())
    t2 = ctx["table"](ctx["group_by"](a, ["task_type"]), n=ctx["count"]())
    tu = ctx["union"](t1, t2)
    assert len(tu) == len(set(cells(t1)) | set(cells(t2)))
    with pytest.raises(SdkError):
        ctx["union"](a, t1)
    with pytest.raises(SdkError):
        ctx["union"](t1, ctx["table"](eps, m=ctx["count"]()))
    with pytest.raises(SdkError):
        ctx["union"]()


# ------------------------------------------------------------------ segment sets and NMS
def segset(nms_clean: bool) -> SegmentSet:
    docs = [
        make_segment_doc(
            "01JD8Z3X6QK4M7N9P2R5T80000", "event_phase", 0, 0.0, 3.0, "CONTACT_START", "APPROACH"
        ),
        make_segment_doc(
            "01JD8Z3X6QK4M7N9P2R5T80000", "event_phase", 1, 3.0, 6.0, "GRASP_LOSS", "APPROACH"
        ),
        make_segment_doc(
            "01JD8Z3X6QK4M7N9P2R5T80001", "event_phase", 0, 0.0, 3.0, "CONTACT_END", "APPROACH"
        ),
    ]
    return SegmentSet.build(
        [make_payload(d) for d in docs],
        nms_clean=nms_clean,
        provenance=Provenance(("search",), exhaustive=False, capped_at=200),
    )


def test_segment_sets_run_nms_before_truncating_counting_or_showing(world: World) -> None:
    ctx = build_ctx(world.env)
    clean = segset(True)
    assert ctx["count"](clean) == 3 and len(ctx["take"](clean, 2)) == 2
    unclean = ctx["union"](segset(True), segset(True))
    assert isinstance(unclean, SegmentSet) and not unclean.nms_clean and len(unclean) == 3
    for call in (
        lambda: ctx["count"](unclean),
        lambda: ctx["take"](unclean, 1),
        lambda: ctx["show"](unclean),
        lambda: ctx["summary"](unclean),
    ):
        with pytest.raises(SdkError) as info:
            call()
        assert info.value.code == "NmsRequired"
    sorted_set = ctx["sort"](clean, "start_sec")
    assert isinstance(sorted_set, SegmentSet) and not sorted_set.nms_clean
    assert not ctx["sort"](clean, "start_sec", descending=True).nms_clean


def test_with_an_nms_hook_unclean_sets_are_cleaned_first(world: World) -> None:
    seen: list[int] = []

    def nms(s: SegmentSet) -> SegmentSet:
        seen.append(len(s))
        return SegmentSet.build(list(s.candidates[:2]), nms_clean=True, provenance=s.provenance)

    from robosearch.casp.sdk import SdkEnv
    from robosearch.casp.structure import IndexStructureReader

    env = SdkEnv.open(
        world.catalog, IndexStructureReader(world.backend), run_id="synthetic-run", nms=nms
    )
    ctx = build_ctx(env)
    u = ctx["union"](segset(True), segset(True))
    assert ctx["count"](u) == 2 and seen == [3]
    taken = ctx["take"](u, 5)
    assert isinstance(taken, SegmentSet) and taken.nms_clean and len(taken) == 2


def test_dedupe_of_a_clean_segment_set_stays_clean_and_where_refuses_segment_sets(
    world: World,
) -> None:
    ctx = build_ctx(world.env)
    clean = segset(True)
    d = ctx["dedupe"](clean, "episode_id")
    assert isinstance(d, SegmentSet) and d.nms_clean and len(d) == 2
    with pytest.raises(SdkError) as info:
        ctx["where"](clean, rank__lte=1)
    assert info.value.code == "WrongType"
    with pytest.raises(SdkError):
        ctx["group_by"](clean, ["episode_id"])
