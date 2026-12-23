"""``search`` and ``similar`` (P8-S2): plans from closed vocabularies, caps, ``within``, caveats,
provenance, charging, host errors and the layering rules.

Every test runs over ``FakeSearchHost`` (hermetic: no index, no orchestrator, no model).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

import robosearch.casp.sdk.retrieval as retrieval
from robosearch.casp.base import SearchPrimitiveHost
from robosearch.casp.sdk import SdkError, SegmentSet
from robosearch.casp.sdk.retrieval import (
    RETRIEVAL_COST_CLASS,
    WITHIN_HARD_FILTER_MAX_IDS,
    build_retrieval_primitives,
    build_search_plan,
    make_nms_hook,
    within_mode_for,
)
from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    CASP_SEARCH_MAX_TOP_K,
    COST_CLASSES,
    EventQuery,
    FilterKind,
    ManifestMismatchError,
    OutcomeRelation,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    VariationAxis,
)

from ._fakes import RUN_ID, World, build_ctx, eid, make_world
from .test_retrieval_fakes import FakeSearchHost, build_docs

pytestmark = pytest.mark.unit

RETRIEVAL_FILE = Path(retrieval.__file__).resolve()
SEED = f"{eid(0)}:event_phase:000"


class Budgetish(Exception):
    """Stands for the runtime's budget exception: it must pass through the SDK untouched."""


def build(
    host: FakeSearchHost | None = None, *, nms: bool = True
) -> tuple[World, FakeSearchHost, dict[str, Any]]:
    fake = host if host is not None else FakeSearchHost(build_docs())
    world = make_world(host=fake, nms=make_nms_hook() if nms else None)
    return world, fake, build_ctx(world.env)


def code_of(call: Any) -> SdkError:
    with pytest.raises(SdkError) as info:
        call()
    return info.value


# ============================================================================== the primitives
def test_search_and_similar_are_merged_into_the_ctx() -> None:
    world, _, ctx = build()
    assert {"search", "similar"} <= set(ctx)
    assert set(RETRIEVAL_COST_CLASS) == {"search", "similar"}
    assert set(RETRIEVAL_COST_CLASS.values()) <= set(COST_CLASSES)
    assert set(build_retrieval_primitives(world.env)) == {"search", "similar"}


def test_a_wrong_argument_list_is_a_structured_error_with_hints() -> None:
    _, host, ctx = build()
    err = code_of(lambda: ctx["search"](txt="grasp"))
    assert err.code == "UnknownArgument" and err.hint is not None and "text" in err.hint
    assert (
        code_of(
            lambda: ctx["search"]("a", None, None, "scene_discovery", None, 5, None, None, 1)
        ).code
        == "BadArguments"
    )
    assert code_of(lambda: ctx["similar"]()).code == "BadArguments"
    assert code_of(lambda: ctx["similar"](SEED, kep="robot_model")).code == "UnknownArgument"
    assert host.calls == []


def test_search_without_a_host_is_unavailable_not_a_crash() -> None:
    world = make_world()
    ctx = build_ctx(world.env)
    err = code_of(lambda: ctx["search"]("grasp"))
    assert err.code == "Unavailable"
    assert code_of(lambda: ctx["similar"](SEED)).code == "Unavailable"


# ====================================================================================== the plan
def _filters(**filters: Any) -> tuple[RangeFilter, ...]:
    return build_search_plan(text="grasp", filters=filters).hard_filters


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"task_type": "stack"}, RangeFilter(field="params.task_type", eq="stack")),
        ({"params.task_type": "stack"}, RangeFilter(field="params.task_type", eq="stack")),
        ({"task_success": True}, RangeFilter(field="params.task_success", eq=True)),
        ({"segment_type": "event_phase"}, RangeFilter(field="segment_type", eq="event_phase")),
        ({"phase_label": "APPROACH"}, RangeFilter(field="phase_label", eq="APPROACH")),
        ({"object_mass_kg": 0.3}, RangeFilter(field="params.object_mass_kg", eq=0.3)),
        (
            {"surface_friction": {"gte": 0.5, "lte": 1.0}},
            RangeFilter(field="params.surface_friction", gte=0.5, lte=1.0),
        ),
        (
            {"peak_contact_force_n": {"gte": 30}},
            RangeFilter(field="sensor_stats.peak_contact_force_n", gte=30.0),
        ),
        (
            {"sensor_stats.anomaly_score": {"lte": 0.5}},
            RangeFilter(field="sensor_stats.anomaly_score", lte=0.5),
        ),
        (
            {"robot_model": ["franka_panda", "ur5e_2f85"]},
            RangeFilter.model_validate(
                {"field": "params.robot_model", "in": ["franka_panda", "ur5e_2f85"]}
            ),
        ),
        (
            {"robot_model": ("ur5e_2f85",)},
            RangeFilter.model_validate({"field": "params.robot_model", "in": ["ur5e_2f85"]}),
        ),
        (
            {"robot_model": {"in": ["a", "b"]}},
            RangeFilter.model_validate({"field": "params.robot_model", "in": ["a", "b"]}),
        ),
        (
            {"robot_model": {"in_": ["a"]}},
            RangeFilter.model_validate({"field": "params.robot_model", "in": ["a"]}),
        ),
        (
            {"robot_model": {"eq": "a"}},
            RangeFilter(field="params.robot_model", eq="a"),
        ),
        ({"mjcf_entities": "object_box"}, RangeFilter(field="mjcf_entities", eq="object_box")),
        (
            {"mjcf_entities": ["object_box", "object_sphere"]},
            RangeFilter.model_validate(
                {"field": "mjcf_entities", "in": ["object_box", "object_sphere"]}
            ),
        ),
        (
            {"episode_id": [eid(1), eid(2)]},
            RangeFilter.model_validate({"field": "episode_id", "in": [eid(1), eid(2)]}),
        ),
        ({"failure_mode": "slip"}, RangeFilter(field="params.failure_mode", eq="slip")),
        ({"ctrl_mode": "impedance"}, RangeFilter(field="params.ctrl_mode", eq="impedance")),
    ],
)
def test_the_plan_is_built_for_every_filter_kind(
    filters: dict[str, Any], expected: RangeFilter
) -> None:
    plan = build_search_plan(text="grasp", filters=filters)
    assert plan.hard_filters == (expected,)
    assert plan.lexical_query == "grasp" and plan.event_query is None
    assert plan.ranking_profile is RankingProfile.scene_discovery


def test_every_filterable_field_has_a_working_filter_of_its_kind() -> None:
    samples = {
        FilterKind.numeric: 1.0,
        FilterKind.boolean: True,
        FilterKind.string: "x",
        FilterKind.string_list: "object_box",
    }
    for path, kind in ALL_FILTERABLE_FIELDS.items():
        if kind is FilterKind.enum:
            continue
        flt = _filters(**{path: samples[kind]})
        assert flt == (RangeFilter(field=path, eq=samples[kind]),), path
    assert len(ALL_FILTERABLE_FIELDS) == 30  # 29 scalar fields plus mjcf_entities


def test_a_set_of_values_gives_a_deterministic_in_filter() -> None:
    first = _filters(robot_model={"b", "a", "c"})
    again = _filters(robot_model={"c", "a", "b"})
    assert first == again and first[0].in_ == ("a", "b", "c")


def test_the_plan_carries_event_profile_and_text() -> None:
    plan = build_search_plan(
        text="  slip then drop ",
        event=["GRASP_LOSS", "OBJECT_DROP"],
        profile="sensor_anomaly_debug",
    )
    assert plan.lexical_query == "slip then drop"
    assert plan.event_query == EventQuery(
        tokens=(PhysicsEventType.GRASP_LOSS, PhysicsEventType.OBJECT_DROP)
    )
    assert (
        plan.event_query is not None and plan.event_query.max_gap == 2 and plan.event_query.ordered
    )
    assert plan.ranking_profile is RankingProfile.sensor_anomaly_debug


@pytest.mark.parametrize(
    ("event", "tokens", "max_gap", "ordered"),
    [
        ("GRASP_LOSS", ("GRASP_LOSS",), 2, True),
        (["grasp_loss", " OBJECT_DROP "], ("GRASP_LOSS", "OBJECT_DROP"), 2, True),
        (("CONTACT_START",), ("CONTACT_START",), 2, True),
        (
            {"tokens": ["GRASP_ACQUIRED", "GRASP_LOSS"], "max_gap": 0, "ordered": False},
            ("GRASP_ACQUIRED", "GRASP_LOSS"),
            0,
            False,
        ),
        ({"tokens": "GRASP_LOSS", "max_gap": 5}, ("GRASP_LOSS",), 5, True),
    ],
)
def test_event_forms(event: Any, tokens: tuple[str, ...], max_gap: int, ordered: bool) -> None:
    query = build_search_plan(event=event).event_query
    assert query is not None
    assert tuple(t.value for t in query.tokens) == tokens
    assert query.max_gap == max_gap and query.ordered is ordered


@pytest.mark.parametrize(
    ("event", "code", "hint_part"),
    [
        (["GRASP_LOS"], "UnknownValue", "GRASP_LOSS"),
        ([], "BadArgument", ""),
        (["CONTACT_START"] * 9, "BadArgument", ""),
        ({"tokens": ["GRASP_LOSS"], "max_gaps": 1}, "UnknownArgument", "max_gap"),
        ({"max_gap": 1}, "BadArgument", ""),
        ({"tokens": ["GRASP_LOSS"], "max_gap": 51}, "OutOfRange", ""),
        ({"tokens": ["GRASP_LOSS"], "max_gap": -1}, "OutOfRange", ""),
        ({"tokens": ["GRASP_LOSS"], "ordered": "yes"}, "WrongType", ""),
        (7, "WrongType", ""),
        ([3], "WrongType", ""),
    ],
)
def test_bad_events_are_refused_with_hints(event: Any, code: str, hint_part: str) -> None:
    err = code_of(lambda: build_search_plan(event=event))
    assert err.code == code
    assert hint_part in (err.hint or "")


def _many_numeric_filters(n: int) -> dict[str, Any]:
    names = [p for p, k in ALL_FILTERABLE_FIELDS.items() if k is FilterKind.numeric]
    return {name: 1.0 for name in names[:n]}


@pytest.mark.parametrize(
    ("filters", "code", "hint_part"),
    [
        ({"tsak_type": "x"}, "UnknownField", "task_type"),
        ({"params.tsak_type": "x"}, "UnknownField", "params.task_type"),
        ({"shape": "box"}, "UnknownField", "episode-level"),
        ({"outcome": "failure"}, "UnknownField", "episodes("),
        ({"material": "metal"}, "UnknownField", "mjcf_entities"),
        ({"in_family": True}, "UnknownField", "within="),
        ({"segment_type": "bogus"}, "UnknownValue", "event_phase"),
        ({"phase_label": "apprach"}, "UnknownValue", "APPROACH"),
        ({"task_type": {"gt": 1}}, "UnknownValue", "gte"),
        ({"task_type": {"gte": 1}}, "BadFilter", "eq or in"),
        ({"object_mass_kg": {"eq": "heavy"}}, "BadFilter", "gte"),
        ({"object_mass_kg": True}, "BadFilter", ""),
        ({"task_success": "yes"}, "BadFilter", ""),
        ({"task_type": 3}, "BadFilter", ""),
        ({"object_mass_kg": float("nan")}, "BadFilter", ""),
        ({"object_mass_kg": {"gte": 2.0, "lte": 1.0}}, "BadFilter", ""),
        ({"mjcf_entities": "bad name!"}, "BadFilter", ""),
        ({"task_type": None}, "WrongType", ""),
        ({"task_type": {"eq": ["a"]}}, "WrongType", ""),
        ({"task_type": [["a"]]}, "WrongType", ""),
        ({"task_type": []}, "BadArgument", ""),
        ({"task_type": {}}, "BadArgument", ""),
        ({"task_type": "a", "params.task_type": "b"}, "BadArgument", ""),
        ({1: "x"}, "WrongType", ""),
        ("task_type=stack", "WrongType", ""),
        (["task_type"], "WrongType", ""),
        ({"robot_model": ["a"] * 257}, "BadArgument", ""),
        (_many_numeric_filters(17), "BadArgument", ""),
    ],
)
def test_vocabulary_errors_are_structured_with_close_matches(
    filters: Any, code: str, hint_part: str
) -> None:
    err = code_of(lambda: build_search_plan(text="x", filters=filters))
    assert err.code == code, (err.code, err.message)
    assert hint_part in (err.hint or ""), err.hint
    assert "<path>" not in err.message


def test_a_filter_value_that_is_a_path_is_just_a_string_never_opened() -> None:
    _, host, ctx = build()
    hits = ctx["search"]("grasp", filters={"episode_id": "file:///etc/passwd"})
    assert isinstance(hits, SegmentSet) and len(hits) == 0
    sent = host.calls[0]["filters"]
    assert sent == (RangeFilter(field="episode_id", eq="file:///etc/passwd"),)


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({}, "EmptyQuery"),
        ({"text": ""}, "WrongType"),
        ({"text": "   "}, "WrongType"),
        ({"text": 3}, "WrongType"),
        ({"text": "x" * 1001}, "OutOfRange"),
        ({"text": "x", "profile": "scene"}, "UnknownValue"),
        ({"text": "x", "profile": None}, "WrongType"),
        ({"text": "x", "usecase": "qa_failure_triag"}, "UnknownValue"),
        ({"text": "x", "usecase": 3}, "WrongType"),
        ({"text": "x", "top_k": 0}, "OutOfRange"),
        ({"text": "x", "top_k": True}, "WrongType"),
        ({"text": "x", "top_k": 5.0}, "WrongType"),
        ({"text": "x", "top_k": "5"}, "WrongType"),
        ({"text": "x", "max_per_episode": 0}, "OutOfRange"),
        ({"text": "x", "max_per_episode": 1001}, "OutOfRange"),
        ({"text": "x", "max_per_episode": "1"}, "WrongType"),
        ({"text": "x", "within": 3.5}, "WrongType"),
        ({"text": "x", "within": [1]}, "WrongType"),
        ({"text": "x", "within": [""]}, "WrongType"),
    ],
)
def test_bad_search_arguments_never_reach_the_host(kwargs: dict[str, Any], code: str) -> None:
    _, host, ctx = build()
    assert code_of(lambda: ctx["search"](**kwargs)).code == code
    assert host.calls == []


def test_unknown_usecase_lists_the_known_names() -> None:
    _, _, ctx = build()
    err = code_of(lambda: ctx["search"]("x", usecase="qa_failure_triag"))
    assert err.hint is not None and "qa_failure_triage" in err.hint


# ==================================================================================== top_k cap
def test_top_k_above_200_is_refused_not_clamped() -> None:
    _, host, ctx = build()
    assert CASP_SEARCH_MAX_TOP_K == 200
    for value in (201, 1000, 100000):
        err = code_of(lambda v=value: ctx["search"]("grasp", top_k=v))
        assert err.code == "OutOfRange" and err.hint is not None and "200" in err.hint
        err2 = code_of(lambda v=value: ctx["similar"](SEED, top_k=v))
        assert err2.code == "OutOfRange"
    assert host.calls == []
    ctx["search"]("grasp", top_k=200)
    ctx["similar"](SEED, top_k=200)
    assert [c["top_k"] for c in host.calls] == [200, 200]


# ==================================================================================== host call
def test_the_host_receives_the_validated_plan() -> None:
    _, host, ctx = build()
    ctx["search"](
        "grasp slip",
        filters={"task_type": "stack", "surface_friction": {"lte": 0.6}},
        event={"tokens": ["GRASP_LOSS"], "max_gap": 1},
        profile="sensor_anomaly_debug",
        top_k=7,
        max_per_episode=2,
    )
    call = host.calls[0]
    assert call["method"] == "search" and call["text"] == "grasp slip" and call["top_k"] == 7
    assert call["filters"] == (
        RangeFilter(field="params.task_type", eq="stack"),
        RangeFilter(field="params.surface_friction", lte=0.6),
    )
    assert call["event"] == EventQuery(tokens=(PhysicsEventType.GRASP_LOSS,), max_gap=1)
    assert call["profile"] is RankingProfile.sensor_anomaly_debug
    assert call["max_per_episode"] == 2 and call["usecase"] is None
    assert call["within_episode_ids"] is None and call["within_segment_ids"] is None


def test_the_default_profile_and_the_usecase_precedence() -> None:
    _, host, ctx = build()
    ctx["search"]("grasp")
    assert host.calls[-1]["profile"] is RankingProfile.scene_discovery
    ctx["search"]("grasp", usecase="qa_failure_triage")
    assert host.calls[-1]["usecase"] == "qa_failure_triage"
    assert host.calls[-1]["profile"] is None  # the preset's profile applies
    ctx["search"]("grasp", usecase="qa_failure_triage", profile="sim_config_match")
    assert host.calls[-1]["profile"] is RankingProfile.sim_config_match  # a given value wins


def test_search_returns_the_hosts_payloads_in_displayed_order() -> None:
    _, host, ctx = build()
    hits = ctx["search"]("franka stack", filters={"task_type": "stack"}, top_k=5)
    assert isinstance(hits, SegmentSet) and 0 < len(hits) <= 5
    direct = host.search(text="franka stack", filters=host.calls[0]["filters"], top_k=5)
    assert hits.candidates == direct.candidates
    assert hits.ids == tuple(c.segment_id for c in direct.candidates)
    assert [r.get("rank") for r in hits] == list(range(1, len(hits) + 1))


def test_fewer_hits_than_top_k_is_fine_and_noted() -> None:
    _, _, ctx = build()
    hits = ctx["search"](event=["GRASP_LOSS", "OBJECT_DROP"], top_k=200)
    assert 0 < len(hits) < 200
    assert any("no back-fill" in n for n in hits.provenance.notes)
    nothing = ctx["search"]("x", filters={"task_type": "no_such_task"})
    assert len(nothing) == 0 and any("no hits" in n for n in nothing.provenance.notes)


def test_a_run_without_embedders_notes_the_lexical_only_text() -> None:
    host = FakeSearchHost(build_docs(), embedders_available=False)
    _, _, ctx = build(host)
    hits = ctx["search"]("grasp")
    assert any("no embedders" in n for n in hits.provenance.notes)
    only_filters = ctx["search"](filters={"task_type": "stack"})
    assert not any("no embedders" in n for n in only_filters.provenance.notes)


# ================================================================================ provenance etc
def test_the_result_is_non_exhaustive_capped_and_nms_clean() -> None:
    _, _, ctx = build()
    hits = ctx["search"]("grasp", top_k=10)
    assert hits.nms_clean is True
    prov = hits.provenance
    assert prov.exhaustive is False and prov.capped_at == 200 and prov.primitives == ("search",)
    assert any(n.startswith("n_fused=") and "n_fused_before_filter=" in n for n in prov.notes)
    similar = ctx["similar"](SEED, top_k=10)
    assert similar.nms_clean is True and similar.provenance.primitives == ("similar",)
    assert similar.provenance.exhaustive is False and similar.provenance.capped_at == 200


def test_n_fused_counts_go_into_the_notes() -> None:
    host = FakeSearchHost(build_docs(), fused_limit=40)
    _, _, ctx = build(host)
    hits = ctx["search"]("grasp", top_k=200)
    assert "n_fused=40, n_fused_before_filter=40" in hits.provenance.notes


def test_the_run_level_caveat_follows_a_call() -> None:
    world, _, ctx = build()
    assert world.env.provenance.caveats() == ()
    ctx["episodes"]()
    assert world.env.provenance.caveats() == ()
    ctx["search"]("grasp", top_k=5)
    caveats = world.env.provenance.caveats()
    assert [c.code for c in caveats] == ["non_exhaustive_search"]
    assert caveats[0].primitives == ("search",)
    ctx["similar"](SEED, top_k=5)
    caveats = world.env.provenance.caveats()
    assert [c.code for c in caveats] == ["non_exhaustive_search"]
    assert caveats[0].primitives == ("search", "similar")


def test_a_refused_call_leaves_no_caveat_and_a_failed_host_call_does() -> None:
    world, host, ctx = build()
    code_of(lambda: ctx["search"]("x", top_k=500))
    assert world.env.provenance.caveats() == ()
    host.fail_with = RuntimeError("boom")
    code_of(lambda: ctx["search"]("x"))
    assert [c.code for c in world.env.provenance.caveats()] == ["non_exhaustive_search"]


def test_a_later_exhaustive_read_cannot_remove_the_caveat() -> None:
    world, _, ctx = build()
    hits = ctx["search"]("grasp", top_k=5)
    exact = ctx["episodes"]()
    assert exact.provenance.exhaustive is True
    assert ctx["episodes"](task_type="stack").provenance.exhaustive is True
    assert world.env.provenance.non_exhaustive_called
    # a result built from the search stays non-exhaustive
    assert ctx["episode_of"](hits).provenance.exhaustive is False


# ==================================================================================== charging
def test_a_call_checks_the_deadline_and_charges_an_expensive_call_and_the_rows() -> None:
    world, _, ctx = build()
    before = world.meter.deadline_checks
    hits = ctx["search"]("grasp", top_k=5)
    assert world.meter.calls == ["expensive"]
    assert world.meter.deadline_checks == before + 1
    assert world.meter.rows == len(hits)
    ctx["similar"](SEED, top_k=5)
    assert world.meter.calls == ["expensive", "expensive"]


def test_the_deadline_is_checked_before_the_host_is_called() -> None:
    world, host, ctx = build()

    def late() -> None:
        raise Budgetish("deadline")

    world.meter.check_deadline = late  # type: ignore[method-assign]
    with pytest.raises(Budgetish):
        ctx["search"]("grasp")
    with pytest.raises(Budgetish):
        ctx["similar"](SEED)
    assert host.calls == []


# ======================================================================================= within
def test_within_an_episode_set_is_an_exact_sorted_hard_filter() -> None:
    world, host, ctx = build()
    scope = ctx["take"](ctx["sort"](ctx["episodes"](), "episode_id", descending=True), 5)
    hits = ctx["search"]("franka", within=scope, top_k=200)
    call = host.calls[0]
    assert call["within_episode_ids"] == tuple(sorted(scope.ids))
    assert call["within_segment_ids"] is None
    assert len(hits) > 0 and set(hits.episode_ids) <= set(scope.ids)
    assert world.env.provenance.caveats()[0].code == "non_exhaustive_search"
    assert [c.code for c in world.env.provenance.caveats()] == ["non_exhaustive_search"]
    assert any("exact hard filter" in n for n in hits.provenance.notes)
    assert hits.provenance.exhaustive is False


def test_within_a_segment_set_uses_its_episodes() -> None:
    _, host, ctx = build()
    first = ctx["search"]("stack", filters={"task_type": "stack"}, top_k=6)
    second = ctx["search"]("franka", within=first, top_k=200)
    assert host.calls[1]["within_episode_ids"] == tuple(sorted(first.episode_ids))
    assert set(second.episode_ids) <= set(first.episode_ids)


def test_within_accepts_ids_rows_tables_and_sets_of_ids() -> None:
    _, host, ctx = build()
    ctx["search"]("x", within=[eid(3), eid(1), eid(3)])
    assert host.calls[-1]["within_episode_ids"] == (eid(1), eid(3))
    ctx["search"]("x", within={eid(3), eid(1)})
    assert host.calls[-1]["within_episode_ids"] == (eid(1), eid(3))
    ctx["search"]("x", within=eid(2))
    assert host.calls[-1]["within_episode_ids"] == (eid(2),)
    row = ctx["facts"](eid(4), events=False)
    ctx["search"]("x", within=row)
    assert host.calls[-1]["within_episode_ids"] == (eid(4),)
    ctx["search"]("x", within=[row, eid(5)])
    assert host.calls[-1]["within_episode_ids"] == (eid(4), eid(5))
    table = ctx["table"](ctx["group_by"](ctx["episodes"](), ["episode_id"]), n=ctx["count"]())
    ctx["search"]("x", within=table)
    assert len(host.calls[-1]["within_episode_ids"]) == 72  # above the cap? no: 72 <= 256
    assert (
        code_of(
            lambda: ctx["search"](
                "x",
                within=ctx["table"](
                    ctx["group_by"](ctx["episodes"](), ["task_type"]), n=ctx["count"]()
                ),
            )
        ).code
        == "UnknownField"
    )


def test_within_segment_ids_filter_on_segment_id() -> None:
    _, host, ctx = build()
    ids = [f"{eid(1)}:event_phase:001", f"{eid(1)}:event_phase:000"]
    hits = ctx["search"]("x", within=ids, top_k=200)
    assert host.calls[0]["within_segment_ids"] == tuple(sorted(ids))
    assert host.calls[0]["within_episode_ids"] is None
    assert set(hits.ids) <= set(ids)
    err = code_of(lambda: ctx["search"]("x", within=[eid(1), ids[0]]))
    assert err.code == "BadArgument" and "mixes" in err.message


def test_within_at_the_cap_is_a_hard_filter_and_above_it_a_flagged_post_filter() -> None:
    world, host, ctx = build()
    at_cap = [eid(10_000 + i) for i in range(WITHIN_HARD_FILTER_MAX_IDS)]
    hits = ctx["search"]("franka", within=at_cap)
    assert within_mode_for(len(at_cap)) == "hard_filter"
    assert [c.code for c in world.env.provenance.caveats()] == ["non_exhaustive_search"]
    assert any("exact hard filter" in n for n in hits.provenance.notes)
    over = [eid(i) for i in range(5)] + [eid(10_000 + i) for i in range(WITHIN_HARD_FILTER_MAX_IDS)]
    assert within_mode_for(len(over)) == "post_filter"
    post = ctx["search"]("franka", within=over, top_k=200)
    assert len(host.calls[-1]["within_episode_ids"]) == len(over)
    codes = [c.code for c in world.env.provenance.caveats()]
    assert codes == ["non_exhaustive_search", "within_post_filter"]
    assert any("post-filter of the fused top 300" in n for n in post.provenance.notes)
    assert post.provenance.exhaustive is False and post.nms_clean is True


def test_a_post_filter_can_return_fewer_hits_even_none_and_never_back_fills() -> None:
    host = FakeSearchHost(build_docs(), fused_limit=6)
    world, _, ctx = build(host)
    wanted = [eid(i) for i in range(70, 72)]  # the last episodes: not in the fused top 6
    padded = [*wanted, *(eid(10_000 + i) for i in range(WITHIN_HARD_FILTER_MAX_IDS))]
    hard = ctx["search"]("franka", within=wanted, top_k=200)
    soft = ctx["search"]("franka", within=padded, top_k=200)
    assert len(hard) > 0  # the hard filter sees them (applied before the top-k)
    assert len(soft) < len(hard)  # the post-filter only sees the fused top 6
    assert world.env.provenance.caveats()[-1].code == "within_post_filter"
    none = ctx["search"]("franka", within=[eid(60), *padded[2:]], top_k=200)
    assert len(none) == 0 and any("no hits" in n for n in none.provenance.notes)


def test_an_empty_within_matches_nothing_without_calling_the_host() -> None:
    world, host, ctx = build()
    nothing = ctx["search"]("x", within=[])
    assert len(nothing) == 0 and nothing.nms_clean and host.calls == []
    assert nothing.provenance.exhaustive is False
    assert [c.code for c in world.env.provenance.caveats()] == ["non_exhaustive_search"]
    empty_set = ctx["search"]("x", within=ctx["episodes"](family="no-family"))
    assert len(empty_set) == 0 and host.calls == []


def test_unknown_within_ids_are_noted_not_refused() -> None:
    _, host, ctx = build()
    hits = ctx["search"]("x", within=[eid(1), eid(9999)])
    assert host.calls[0]["within_episode_ids"] == (eid(1), eid(9999))
    assert any("1 ids are not episodes of this run" in n for n in hits.provenance.notes)


def test_within_alone_is_a_valid_query_and_ands_with_the_filters() -> None:
    _, host, ctx = build()
    hits = ctx["search"](
        within=[eid(0), eid(1)], filters={"segment_type": "event_phase"}, top_k=200
    )
    assert len(hits) > 0 and all(r.get("segment_type") == "event_phase" for r in hits)
    assert host.calls[0]["text"] is None


def test_the_host_must_report_the_within_mode_it_applied() -> None:
    class Lying(FakeSearchHost):
        def search(self, **kwargs: Any) -> Any:  # type: ignore[override]
            result = super().search(**kwargs)
            from dataclasses import replace

            return replace(result, within_mode="none")

    _, _, ctx = build(Lying(build_docs()))
    err = code_of(lambda: ctx["search"]("x", within=[eid(1)]))
    assert err.code == "HostContract"


def test_a_host_that_returns_more_than_top_k_is_refused() -> None:
    class Greedy(FakeSearchHost):
        def search(self, **kwargs: Any) -> Any:  # type: ignore[override]
            return super().search(**{**kwargs, "top_k": kwargs["top_k"] + 5})

    _, _, ctx = build(Greedy(build_docs()))
    assert code_of(lambda: ctx["search"]("x", top_k=3)).code == "HostContract"


# ====================================================================================== errors
@pytest.mark.parametrize(
    ("raised", "code"),
    [
        (LookupError("segment /Users/me/lake/x not in the index"), "UnknownSegment"),
        (KeyError("/Users/me/secret"), "UnknownSegment"),
        (ValueError("bad plan in /Users/me/configs/x.yaml"), "SearchRefused"),
        (
            ManifestMismatchError(["dims 768 != 512 at /Users/me/index/manifest.json"]),
            "ManifestMismatch",
        ),
        (
            RuntimeError("every recall leg failed: /Users/me/data/index/docs.duckdb locked"),
            "SearchFailed",
        ),
        (OSError(13, "permission denied", "/Users/me/data/index/docs.duckdb"), "SearchFailed"),
    ],
)
def test_host_failures_become_scrubbed_sdk_errors(raised: BaseException, code: str) -> None:
    _, host, ctx = build()
    host.fail_with = raised
    for call in (lambda: ctx["search"]("x"), lambda: ctx["similar"](SEED)):
        err = code_of(call)
        assert err.code == code, (err.code, err.message)
        assert "/Users" not in err.message and "/Users" not in (err.hint or "")
        assert "duckdb" not in err.message or "<path>" in err.message


def test_the_runtimes_own_exceptions_pass_through() -> None:
    _, host, ctx = build()
    host.fail_with = Budgetish("deadline")
    with pytest.raises(Budgetish):
        ctx["search"]("x")
    with pytest.raises(Budgetish):
        ctx["similar"](SEED)


def test_a_host_failure_never_leaks_a_python_traceback_chain() -> None:
    _, host, ctx = build()
    host.fail_with = RuntimeError("inner")
    err = code_of(lambda: ctx["search"]("x"))
    assert err.__cause__ is None and err.__suppress_context__


# ======================================================================================= similar
def test_similar_takes_a_row_of_a_search_result_or_an_id() -> None:
    _, host, ctx = build()
    hits = ctx["search"]("franka", top_k=3)
    from_row = ctx["similar"](hits[0], top_k=5)
    from_id = ctx["similar"](hits[0].get("segment_id"), top_k=5)
    assert from_row.candidates == from_id.candidates
    assert host.calls[-1]["segment_id"] == hits[0].get("segment_id")
    assert all(c.segment_id != hits[0].get("segment_id") for c in from_row.candidates)
    structure_row = ctx["segments_of"](eid(2))[0]
    assert ctx["similar"](structure_row, top_k=2) is not None


@pytest.mark.parametrize(
    "segment",
    [
        3,
        None,
        ["x"],
        "",
        "not-a-segment-id",
        "a:b",
        f"{eid(0)}:event_phase",
        f"{eid(0)}:bogus_type:000",
        f"{eid(0)}:event_phase:abc",
        f"{eid(9999)}:event_phase:000",
        f"{eid(0)}:event_phase:000:extra",
        "file:///etc/passwd",
    ],
)
def test_similar_refuses_a_segment_that_is_not_a_row_or_a_known_id(segment: Any) -> None:
    _, host, ctx = build()
    err = code_of(lambda: ctx["similar"](segment))
    assert err.code in {"WrongType", "UnknownSegment"}
    assert "/etc" not in err.message
    assert host.calls == []


def test_similar_refuses_a_whole_set_and_a_row_without_a_segment_id() -> None:
    _, host, ctx = build()
    hits = ctx["search"]("franka", top_k=3)
    err = code_of(lambda: ctx["similar"](hits))
    assert err.code == "WrongType" and err.hint is not None and "one row" in err.hint
    assert code_of(lambda: ctx["similar"](ctx["episodes"]()[0])).code == "WrongType"
    assert len(host.calls) == 1  # only the search


def test_similar_sends_a_validated_variation_request() -> None:
    _, host, ctx = build()
    ctx["similar"](
        SEED,
        keep=["robot_model", "task_type"],
        vary="object",
        outcome="opposite",
        top_k=9,
        max_per_episode=2,
    )
    call = host.calls[-1]
    variation = call["variation"]
    assert variation.keep == (VariationAxis.robot_model, VariationAxis.task_type)
    assert variation.vary == (VariationAxis.object_entity,)
    assert variation.outcome is OutcomeRelation.opposite
    assert call["top_k"] == 9 and call["max_per_episode"] == 2 and call["usecase"] is None
    ctx["similar"](SEED)
    default = host.calls[-1]["variation"]
    assert default.keep == () and default.vary == () and default.outcome is OutcomeRelation.any
    for axis in ("robot_model", "task_type", "object", "task_success", "friction_bin", "mass_bin"):
        ctx["similar"](SEED, vary=[axis])
        assert host.calls[-1]["variation"].vary[0].value == axis


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"keep": "robot"}, "UnknownValue"),
        ({"vary": ["task_type", "mass"]}, "UnknownValue"),
        ({"outcome": "different"}, "UnknownValue"),
        ({"outcome": 3}, "WrongType"),
        ({"keep": 3}, "WrongType"),
        ({"keep": ["robot_model"], "vary": ["robot_model"]}, "BadVariation"),
        ({"keep": ["robot_model", "robot_model"]}, "BadVariation"),
        ({"outcome": "same", "keep": ["task_success"]}, "BadVariation"),
        ({"outcome": "opposite", "vary": ["task_success"]}, "BadVariation"),
        ({"top_k": 0}, "OutOfRange"),
        ({"max_per_episode": 0}, "OutOfRange"),
    ],
)
def test_similar_vocabulary_errors(kwargs: dict[str, Any], code: str) -> None:
    _, host, ctx = build()
    err = code_of(lambda: ctx["similar"](SEED, **kwargs))
    assert err.code == code, (err.code, err.message)
    if code == "UnknownValue" and "robot" in str(kwargs):
        assert err.hint is not None and "robot_model" in err.hint
    assert host.calls == []


def test_similar_results_honour_keep_vary_and_outcome_through_the_host() -> None:
    docs = build_docs()
    _, _, ctx = build(FakeSearchHost(docs))
    seed = next(d for d in docs if d.segment_id == SEED)
    same_robot = ctx["similar"](SEED, keep="robot_model", top_k=200)
    other_robot = ctx["similar"](SEED, vary="robot_model", top_k=200)
    assert len(same_robot) > 0 and len(other_robot) > 0
    by_id = {d.segment_id: d for d in docs}
    assert all(by_id[i].params.robot_model == seed.params.robot_model for i in same_robot.ids)
    assert all(by_id[i].params.robot_model != seed.params.robot_model for i in other_robot.ids)
    opposite = ctx["similar"](SEED, outcome="opposite", top_k=200)
    assert all(by_id[i].params.task_success != seed.params.task_success for i in opposite.ids)


def test_host_variation_refusals_are_structured() -> None:
    docs = build_docs()
    docs[0] = docs[0].model_copy(update={"mjcf_entities": ["table"]})  # the seed has no object
    _, _, ctx = build(FakeSearchHost(docs))
    err = code_of(lambda: ctx["similar"](SEED, keep="object"))
    assert err.code == "SearchRefused" and "object" in err.message
    assert ctx["similar"](SEED, top_k=3) is not None


def test_similar_of_a_segment_missing_from_the_index_is_an_unknown_segment() -> None:
    docs = [d for d in build_docs() if d.segment_id != SEED]
    _, _, ctx = build(FakeSearchHost(docs))
    assert code_of(lambda: ctx["similar"](SEED)).code == "UnknownSegment"


# ========================================================================================== NMS
def _spy_world() -> tuple[World, FakeSearchHost, dict[str, Any], list[int]]:
    seen: list[int] = []
    inner = make_nms_hook()

    def spy(segments: SegmentSet) -> SegmentSet:
        seen.append(len(segments))
        return inner(segments)

    host = FakeSearchHost(build_docs())
    world = make_world(host=host, nms=spy)
    return world, host, build_ctx(world.env), seen


SCOPE = [eid(i) for i in range(10)]


def test_a_search_result_is_clean_and_needs_no_nms_on_any_emit_path() -> None:
    _, _, ctx, seen = _spy_world()
    hits = ctx["search"](within=SCOPE, filters={"segment_type": "event_phase"}, top_k=200)
    assert hits.nms_clean and len(hits) == 30
    assert ctx["count"](hits) == 30
    assert len(ctx["take"](hits, 5)) == 5
    assert isinstance(ctx["show"](hits, 3), str) and isinstance(ctx["summary"](hits), str)
    assert len(ctx["dedupe"](hits, "episode_id")) == 10
    assert seen == []  # a clean set never runs the hook


def test_a_union_of_two_overlapping_searches_is_unclean_and_every_emit_path_runs_nms() -> None:
    _, _, ctx, seen = _spy_world()
    phases = ctx["search"](within=SCOPE, filters={"segment_type": "event_phase"}, top_k=200)
    windows = ctx["search"](within=SCOPE, filters={"segment_type": "sliding_2s"}, top_k=200)
    assert phases.nms_clean and windows.nms_clean and len(phases) == 30 and len(windows) == 10
    union = ctx["union"](phases, windows)
    assert isinstance(union, SegmentSet) and not union.nms_clean and len(union) == 40
    # each 2 s window [1, 3] overlaps its episode's first phase [0, 3] with IoU 2/3 > 0.3, and the
    # phase comes first in the union, so NMS drops the 10 windows
    assert ctx["count"](union) == 30 and seen == [40]
    assert len(ctx["take"](union, 100)) == 30 and seen == [40, 40]
    assert isinstance(ctx["show"](union, 5), str) and seen == [40, 40, 40]
    assert isinstance(ctx["summary"](union), str) and len(seen) == 4
    swapped = ctx["union"](windows, phases)  # the window now comes first: the phase loses
    assert ctx["count"](swapped) == 30 + 10 - 10  # window kept, first phase of each episode dropped
    cut = ctx["take"](union, 100)
    assert cut.nms_clean and all(r.get("segment_type") == "event_phase" for r in cut)


def test_without_the_hook_an_unclean_set_raises_nms_required_on_every_emit_path() -> None:
    _, _, ctx = build(nms=False)
    phases = ctx["search"](within=SCOPE, filters={"segment_type": "event_phase"}, top_k=200)
    windows = ctx["search"](within=SCOPE, filters={"segment_type": "sliding_2s"}, top_k=200)
    union = ctx["union"](phases, windows)
    for call in (
        lambda: ctx["count"](union),
        lambda: ctx["take"](union, 3),
        lambda: ctx["show"](union),
        lambda: ctx["summary"](union),
    ):
        assert code_of(call).code == "NmsRequired"
    assert ctx["count"](phases) == 30  # the clean operand is fine


def test_sort_makes_a_set_unclean_and_the_next_cut_runs_nms() -> None:
    _, _, ctx, seen = _spy_world()
    hits = ctx["search"](within=SCOPE, top_k=200)
    ordered = ctx["sort"](hits, "start_sec")
    assert not ordered.nms_clean
    taken = ctx["take"](ordered, 1000)
    assert taken.nms_clean and seen == [len(hits)]
    assert len(taken) == len(hits)  # the search was already clean: NMS removes nothing


def test_the_nms_hook_is_per_episode_idempotent_and_keeps_provenance() -> None:
    _, _, ctx = build()
    phases = ctx["search"](within=SCOPE, filters={"segment_type": "event_phase"}, top_k=200)
    windows = ctx["search"](within=SCOPE, filters={"segment_type": "sliding_2s"}, top_k=200)
    union = ctx["union"](phases, windows)
    hook = make_nms_hook()
    once = hook(union)
    assert once.nms_clean and len(once) == 30 and once.provenance == union.provenance
    twice = hook(once)
    assert twice.candidates == once.candidates
    assert [r.get("rank") for r in once] == list(range(1, 31))
    assert once.provenance.exhaustive is False and once.provenance.capped_at == 200
    strict = make_nms_hook(iou_threshold=0.9)
    assert len(strict(union)) == 40  # an IoU of 2/3 is below 0.9: nothing is suppressed


# ==================================================================================== layering
def _retrieval_tree() -> ast.Module:
    return ast.parse(RETRIEVAL_FILE.read_text(encoding="utf-8"))


def test_retrieval_never_calls_recall_or_any_write_and_imports_no_forbidden_layer() -> None:
    tree = _retrieval_tree()
    forbidden_attrs = {
        "recall",
        "fetch",
        "feed",
        "upsert",
        "delete",
        "append_episodes",
        "append_segments",
        "open",
        "rerank",
        "finalize",
        "write_text",
        "write_bytes",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, (node.attr, node.lineno)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {
                "exec",
                "eval",
                "compile",
                "open",
                "getattr",
                "setattr",
                "__import__",
            }
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    for name in names:
        assert not name.startswith(
            (
                "robosearch.ltr",
                "robosearch.index",
                "robosearch.providers",
                "robosearch.pipeline",
                "robosearch.sim",
                "robosearch.api",
                "robosearch.agentic",
                "robosearch.storage",
                "robosearch.casp.lang",
                "robosearch.search.orchestrator",
                "robosearch.search._orchestrator",
                "robosearch.search.ranker",
                "robosearch.cli",
            )
        ), name
        assert name.split(".")[0] != "robosearch" or name.startswith(
            (
                "robosearch.schemas",
                "robosearch.casp.base",
                "robosearch.casp.sdk",
                "robosearch.search.postprocess",
                "robosearch.search.usecases",
            )
        ), name
    source = RETRIEVAL_FILE.read_text(encoding="utf-8")
    assert ".recall(" not in source


def test_the_host_protocol_has_no_raw_ranking_method() -> None:
    members = {name for name in dir(SearchPrimitiveHost) if not name.startswith("_")}
    assert {"search", "similar", "pins", "index_name", "embedders_available"} <= members
    assert not members & {"recall", "feed", "fetch", "rerank", "finalize"}


def test_importing_retrieval_loads_no_orchestrator_reranker_or_index() -> None:
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import robosearch.casp.sdk.retrieval\n"
        "heavy = ('robosearch.ltr', 'robosearch.index.local_backend', 'robosearch.pipeline',\n"
        "         'robosearch.search.orchestrator', 'robosearch.providers.mlx_local')\n"
        "sdks = ('mujoco', 'torch', 'lightgbm', 'openai', 'transformers')\n"
        "bad = [m for m in sys.modules if m.startswith(heavy) or m.split('.')[0] in sdks]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-600:]


def test_the_within_cap_rule() -> None:
    assert within_mode_for(None) == "none"
    assert within_mode_for(0) == "hard_filter"
    assert within_mode_for(WITHIN_HARD_FILTER_MAX_IDS) == "hard_filter"
    assert within_mode_for(WITHIN_HARD_FILTER_MAX_IDS + 1) == "post_filter"


def test_results_are_deterministic_across_independent_worlds() -> None:
    def battery() -> list[object]:
        _, _, ctx = build()
        hits = ctx["search"](
            "franka", filters={"task_type": "stack"}, within={eid(i) for i in range(30)}, top_k=20
        )
        return [hits.ids, hits.provenance, ctx["similar"](hits[0], keep="task_type", top_k=10).ids]

    assert battery() == battery()
    assert RUN_ID == "synthetic-run"
