# ruff: noqa: E501  (policy sources are data: long one-line literals are the readable form)
"""``ctx.result``: caveats a policy cannot remove, declared stops, NMS and the output cap."""

from __future__ import annotations

import pytest

from robosearch.casp.sdk import SdkEnv
from robosearch.schemas import CAVEAT_CODES, CallLimits

from ._support import (
    FakeRetrieval,
    World,
    default_budget,
    eid,
    make_world,
    overlapping_payloads,
    run_policy,
)

pytestmark = pytest.mark.unit

SEARCH_THEN_ANSWER = """
def policy(ctx, objective):
    hits = ctx.search("grasp")
    return ctx.result(items=hits, unresolved={unresolved}, stop={stop})
"""


def _search_run(unresolved: str, stop: str, *, world_kwargs: dict[str, object] | None = None):  # type: ignore[no-untyped-def]
    world = make_world(**(world_kwargs or {}))  # type: ignore[arg-type]
    phase, _ = overlapping_payloads(0)
    fake = FakeRetrieval(world, {"grasp": [phase]})
    source = SEARCH_THEN_ANSWER.format(unresolved=unresolved, stop=stop)
    return world, run_policy(world, source, primitives_extra=fake.extras())


# --------------------------------------------------------------------- run-level caveat rule
@pytest.mark.parametrize("unresolved", ["[]", "None", '""', '[""]', '["all good"]'])
def test_a_policy_cannot_remove_the_caveat_of_a_search_it_called(unresolved: str) -> None:
    _, run = _search_run(unresolved, '"objective_satisfied"')
    result = run.result
    assert result.satisfied and result.termination_reason == "objective_satisfied"
    assert [c.code for c in result.caveats] == ["non_exhaustive_search"]
    caveat = result.caveats[0]
    assert caveat.primitives == ("search",)
    assert caveat.text in result.unresolved  # the schema also enforces it
    assert "recall is not guaranteed" in caveat.text and "200" in caveat.text


def test_the_declared_unresolved_is_merged_never_replaced() -> None:
    _, run = _search_run('["the twin check is still open"]', '"diminishing_returns"')
    assert run.result.unresolved[0] == "the twin check is still open"
    assert run.result.unresolved[1:] == tuple(c.text for c in run.result.caveats)
    assert not run.result.satisfied and run.result.termination_reason == "diminishing_returns"


def test_a_search_whose_output_is_ignored_still_flags_the_answer() -> None:
    world = make_world()
    phase, _ = overlapping_payloads(0)
    fake = FakeRetrieval(world, {"grasp": [phase]})
    source = """
def policy(ctx, objective):
    ignored = ctx.search("grasp")
    return ctx.result(items=ctx.episodes(task_type="stack"), stop="objective_satisfied")
"""
    run = run_policy(world, source, primitives_extra=fake.extras())
    assert run.result.caveats and run.result.items
    assert run.result.caveats[0].text in run.result.unresolved


def test_a_catalog_only_answer_carries_no_caveat() -> None:
    world = make_world()
    run = run_policy(
        world,
        'def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes(task_type="stack"))\n',
    )
    assert run.result.caveats == () and run.result.unresolved == ()


def test_a_failed_run_keeps_the_caveat_too() -> None:
    world = make_world()
    phase, _ = overlapping_payloads(0)
    fake = FakeRetrieval(world, {"grasp": [phase]})
    source = 'def policy(ctx, objective):\n    h = ctx.search("grasp")\n    return 1 // 0\n'
    run = run_policy(world, source, primitives_extra=fake.extras())
    assert run.error_class == "RuntimeError"
    assert run.result.caveats and run.result.caveats[0].text in run.result.unresolved


# ------------------------------------------------------------------------------- stop rules
@pytest.mark.parametrize("stop", ["budget_exhausted", "error", "stopped", "done", "True"])
def test_a_policy_cannot_declare_the_runtime_terminations(stop: str) -> None:
    world = make_world()
    quoted = stop if stop == "True" else f'"{stop}"'
    run = run_policy(
        world, f"def policy(ctx, objective):\n    return ctx.result(items=[], stop={quoted})\n"
    )
    assert run.error_class == "PrimitiveError" and run.errors[0].code == "BadStop"
    assert run.errors[0].hint is not None and "objective_satisfied" in run.errors[0].hint


@pytest.mark.parametrize(
    ("stop", "satisfied"),
    [("objective_satisfied", True), ("diminishing_returns", False), ("no_results", False)],
)
def test_a_policy_may_declare_exactly_three_terminations(stop: str, satisfied: bool) -> None:
    run = run_policy(
        make_world(),
        f'def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes(), stop="{stop}")\n',
    )
    assert run.result.termination_reason == stop and run.result.satisfied is satisfied
    assert run.declared_stop == stop


def test_the_default_termination_follows_the_answer() -> None:
    world = make_world()
    full = run_policy(
        world, "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes())\n"
    )
    assert full.result.termination_reason == "objective_satisfied"
    empty = run_policy(world, "def policy(ctx, objective):\n    return ctx.result(items=[])\n")
    assert empty.result.termination_reason == "no_results"


# ----------------------------------------------------------------------------------- items
def test_items_may_be_a_set_ids_rows_or_evidence() -> None:
    world = make_world()
    source = f"""
def policy(ctx, objective):
    eps = ctx.take(ctx.episodes(outcome="failure"), 3)
    ev = []
    for ep in eps:
        ev.append(ctx.evidence(ep, "failed", checks=[ctx.check(ep, "outcome_is", "failure")]))
    return ctx.result(items=ev + ["{eid(1)}"])
"""
    run = run_policy(world, source)
    assert run.error_class is None
    kinds = [(i.kind, i.evidence is not None) for i in run.result.items]
    assert kinds == [("episode", True)] * 3 + [("episode", False)]
    assert run.result.items[3].episode_id == eid(1)
    from_set = run_policy(
        world,
        "def policy(ctx, objective):\n    return ctx.result(items=ctx.take(ctx.episodes(), 4))\n",
    )
    assert [i.episode_id for i in from_set.result.items] == [eid(i) for i in range(4)]


@pytest.mark.parametrize(
    "items",
    [
        '["no-such-episode"]',
        "[eid]",
        '["01JD8Z3X6QK4M7N9P2R5T81000"]',
        "[3]",
        "ctx.table(ctx.group_by(ctx.episodes(), keys=['task_type']), n=ctx.count())",
    ],
)
def test_an_item_that_is_not_an_episode_of_this_run_is_refused(items: str) -> None:
    world = make_world()
    # 01JD8Z3X6QK4M7N9P2R5T81000 is an episode of ANOTHER run: it must not leak in
    run = run_policy(
        world,
        f"def policy(ctx, objective):\n    eid = 'x'\n    return ctx.result(items={items})\n",
    )
    assert run.error_class == "PrimitiveError", run.errors
    assert run.errors[0].code in {"UnknownItem", "WrongType"}
    assert not run.result.items


def test_a_contradicted_claim_is_returned_as_a_contradiction_never_dropped() -> None:
    world = make_world()
    source = """
def policy(ctx, objective):
    ok = ctx.episodes(outcome="success")
    ep = ctx.take(ok, 1)[0]
    good = ctx.evidence(ep, "it succeeded", checks=[ctx.check(ep, "outcome_is", "success")])
    bad = ctx.evidence(ep, "it failed", checks=[ctx.check(ep, "outcome_is", "failure")])
    return ctx.result(items=[good, bad])
"""
    run = run_policy(world, source)
    assert len(run.result.items) == 1 and run.result.items[0].evidence is not None
    assert len(run.result.contradictions) == 1
    assert (
        run.result.contradictions[0].claim == "it failed"
        and run.result.contradictions[0].contradicted
    )


def test_the_claim_text_is_scrubbed_of_paths_and_keys() -> None:
    world = make_world()
    source = """
def policy(ctx, objective):
    ep = ctx.take(ctx.episodes(), 1)[0]
    ev = ctx.evidence(ep, "see /Users/someone/data/lake and GEMINI_API_KEY=AIzaSyFAKEFAKEFAKEFAKEFAKEFAKE00")
    return ctx.result(items=[ev], unresolved="open item at /Users/someone/x")
"""
    run = run_policy(world, source)
    blob = run.result.model_dump_json()
    assert "/Users" not in blob and "AIza" not in blob
    assert run.result.items[0].evidence is not None


# ------------------------------------------------------------------------------------ NMS
UNION_POLICY = """
def policy(ctx, objective):
    a = ctx.search("a")
    b = ctx.search("b")
    both = ctx.union(a, b)
    return ctx.result(items=both)
"""


def _two_searches(world: World) -> FakeRetrieval:
    phase, window = overlapping_payloads(0)
    other_phase, _ = overlapping_payloads(4)
    return FakeRetrieval(world, {"a": [phase], "b": [window, other_phase]})


def test_a_union_of_two_overlapping_searches_is_nms_cleaned_before_it_is_emitted() -> None:
    world = make_world()
    run = run_policy(world, UNION_POLICY, primitives_extra=_two_searches(world).extras())
    assert run.error_class is None
    ids = [(i.episode_id, i.start_sec, i.end_sec) for i in run.result.items]
    # the sliding window [1, 3) overlaps the phase [0, 3) of the same episode (IoU 2/3): removed
    assert ids == [(eid(0), 0.0, 3.0), (eid(4), 0.0, 3.0)]
    assert [i.rank for i in run.result.items] == [1, 2]


def test_a_union_cannot_be_emitted_without_an_nms_hook() -> None:
    world = make_world(with_nms=False)
    run = run_policy(world, UNION_POLICY, primitives_extra=_two_searches(world).extras())
    assert run.error_class == "PrimitiveError" and run.errors[0].code == "NmsRequired"
    assert not run.result.items


def test_a_clean_search_result_needs_no_hook() -> None:
    world = make_world(with_nms=False)
    fake = _two_searches(world)
    run = run_policy(
        world,
        'def policy(ctx, objective):\n    return ctx.result(items=ctx.search("b"))\n',
        primitives_extra=fake.extras(),
    )
    assert run.error_class is None and len(run.result.items) == 2


def test_a_list_of_segments_from_two_searches_is_cleaned_and_the_removal_is_stated() -> None:
    world = make_world()
    source = """
def policy(ctx, objective):
    a = ctx.search("a")
    b = ctx.search("b")
    segs = []
    for s in a:
        segs.append(s)
    for s in b:
        segs.append(s)
    return ctx.result(items=segs)
"""
    run = run_policy(world, source, primitives_extra=_two_searches(world).extras())
    assert run.error_class is None, run.errors
    assert [i.episode_id for i in run.result.items] == [eid(0), eid(4)]
    assert any("Temporal IoU NMS" in text for text in run.result.unresolved)


def test_a_subset_of_one_clean_search_is_clean_without_the_hook() -> None:
    world = make_world(with_nms=False)
    source = """
def policy(ctx, objective):
    b = ctx.search("b")
    segs = []
    for s in b:
        segs.append(s)
    return ctx.result(items=segs)
"""
    run = run_policy(world, source, primitives_extra=_two_searches(world).extras())
    assert run.error_class is None and len(run.result.items) == 2


def test_a_structure_row_is_not_a_segment_item() -> None:
    world = make_world()
    source = f"""
def policy(ctx, objective):
    rows = ctx.segments_of("{eid(0)}")
    keep = []
    for r in rows:
        keep.append(r)
    return ctx.result(items=keep)
"""
    run = run_policy(world, source)
    assert run.error_class == "PrimitiveError" and run.errors[0].code == "UnknownItem"
    assert "search" in (run.errors[0].hint or "")


def test_a_segment_item_takes_its_interval_from_the_stored_payload() -> None:
    world = make_world()
    phase, _ = overlapping_payloads(2)
    fake = FakeRetrieval(world, {"a": [phase]})
    run = run_policy(
        world,
        'def policy(ctx, objective):\n    return ctx.result(items=ctx.search("a"))\n',
        primitives_extra=fake.extras(),
    )
    (item,) = run.result.items
    assert item.kind == "segment" and item.segment_id == phase.segment_id
    assert (item.start_sec, item.end_sec) == (phase.segment.start_sec, phase.segment.end_sec)
    assert item.rank == 1


# ------------------------------------------------------------------------------ output cap
def test_a_result_over_the_row_cap_is_cut_with_the_truncation_caveat() -> None:
    world = make_world(budget=default_budget(output_rows=5))
    run = run_policy(
        world, "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes())\n"
    )
    assert run.error_class is None and len(run.result.items) == 5
    assert [i.episode_id for i in run.result.items] == [eid(i) for i in range(5)]
    assert [c.code for c in run.result.caveats] == ["output_truncated"]
    assert run.result.caveats[0].text in run.result.unresolved
    assert run.stats.output_rows == 5


def test_a_result_over_the_byte_cap_is_cut_by_bytes() -> None:
    world = make_world(budget=default_budget(output_bytes=400))
    run = run_policy(
        world, "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes())\n"
    )
    assert 0 < len(run.result.items) < 10
    assert run.stats.output_bytes <= 400
    assert "output_truncated" in [c.code for c in run.result.caveats]


def test_a_table_over_the_cap_is_cut_with_an_unresolved_entry() -> None:
    world = make_world(budget=default_budget(output_rows=4))
    source = """
def policy(ctx, objective):
    t = ctx.table(ctx.group_by(ctx.episodes(), keys=["task_type", "shape", "robot_model"]), n=ctx.count())
    return ctx.result(table=t)
"""
    run = run_policy(world, source)
    assert run.result.table is not None and len(run.result.table.rows) == 4
    assert any("cut at its size cap" in u for u in run.result.unresolved)


def test_an_output_where_nothing_fits_is_a_budget_error() -> None:
    world = make_world(budget=default_budget(output_bytes=20))
    run = run_policy(
        world, "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes())\n"
    )
    assert run.error_class == "BudgetExceeded" and run.budget_kind == "output_bytes"
    assert run.result.termination_reason == "budget_exhausted"


def test_a_list_longer_than_any_set_can_be_is_stopped_at_the_output_budget() -> None:
    world = make_world(budget=default_budget(steps=2_000_000))
    source = """
def policy(ctx, objective):
    xs = [str(i) for i in range(30000)]
    return ctx.result(items=xs)
"""
    run = run_policy(world, source)
    assert run.error_class == "BudgetExceeded" and run.budget_kind in {
        "output_rows",
        "container_size",
    }


def test_the_caveat_codes_of_the_schema_are_all_reachable_names() -> None:
    assert set(CAVEAT_CODES) == {
        "non_exhaustive_search",
        "within_post_filter",
        "filter_after_nms",
        "output_truncated",
    }


def test_the_env_is_not_changed_by_result_assembly() -> None:
    world = make_world()
    before = world.env.snapshot.sha256
    run_policy(world, "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes())\n")
    world.env.recheck()
    assert world.env.snapshot.sha256 == before
    assert isinstance(world.env, SdkEnv)
    assert world.budget.calls == CallLimits(free=10_000, cheap=2_000, moderate=500, expensive=50)
