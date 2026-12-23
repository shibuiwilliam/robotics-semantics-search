# ruff: noqa: E501  (policy sources are data: long one-line literals are the readable form)
"""P8-V1 review fixes at the runtime level: one segment at one rank, subscripts and iteration of
handles, and waiting for the worker threads abandoned at a deadline."""

from __future__ import annotations

import threading
import time

import pytest

from robosearch.casp.runtime import PolicyRun, wait_for_abandoned
from robosearch.casp.sdk import read_surface_sha256

from ._support import (
    FakeRetrieval,
    World,
    default_budget,
    make_world,
    overlapping_payloads,
    run_policy,
)

pytestmark = pytest.mark.unit


def _result_segments(source: str, results: dict[str, list[str]]) -> list[tuple[str, int]]:
    """``results`` maps a query to the payloads it returns: ``phase`` and/or ``window``."""
    world = make_world()
    phase, window = overlapping_payloads(0)
    named = {"phase": phase, "window": window}
    fake = FakeRetrieval(world, {q: [named[n] for n in names] for q, names in results.items()})
    run = run_policy(world, source, primitives_extra=fake.extras())
    assert run.error_class is None, run.errors
    return [(i.segment_id or "", i.rank or 0) for i in run.result.items if i.kind == "segment"]


# ------------------------------------------------------------------ MAJOR 2: no duplicate ranks
def test_the_same_row_listed_several_times_is_one_segment_at_one_rank() -> None:
    source = "def policy(ctx, objective):\n    hits = ctx.search('a')\n    row = hits.rows[0]\n    return ctx.result(items=[row, row, row])\n"
    segments = _result_segments(source, {"a": ["phase"]})
    assert [rank for _, rank in segments] == [1] and len({sid for sid, _ in segments}) == 1


def test_the_same_segment_id_listed_twice_is_one_segment() -> None:
    source = "def policy(ctx, objective):\n    hits = ctx.search('a')\n    sid = hits.rows[0].segment_id\n    return ctx.result(items=[sid, sid])\n"
    segments = _result_segments(source, {"a": ["phase"]})
    assert len(segments) == 1 and segments[0][1] == 1


def test_a_duplicate_does_not_change_order_or_overlap_handling_of_the_rest() -> None:
    two = "def policy(ctx, objective):\n    a = ctx.search('a')\n    b = ctx.search('b')\n    return ctx.result(items=[a.rows[0], b.rows[0], a.rows[0]])\n"
    segments = _result_segments(two, {"a": ["phase"], "b": ["window"]})
    # the window of the same episode overlaps the phase (IoU 2/3): NMS keeps the first-listed one
    assert len(segments) == 1 and segments[0][1] == 1
    ordered = (
        "def policy(ctx, objective):\n    a = ctx.search('a')\n    return ctx.result(items=a)\n"
    )
    plain = _result_segments(ordered, {"a": ["phase", "window"]})
    assert [rank for _, rank in plain] == list(range(1, len(plain) + 1))


def test_the_ledger_requires_unique_ids_for_a_clean_subset() -> None:
    from robosearch.casp.runtime_result import SegmentLedger
    from robosearch.casp.sdk import Provenance, SegmentSet

    phase, _ = overlapping_payloads(0)
    ledger = SegmentLedger()
    ledger.harvest(SegmentSet.build([phase], nms_clean=True, provenance=Provenance(("search",))))
    sid = phase.segment_id
    assert ledger.is_clean_subset([sid])
    assert not ledger.is_clean_subset([sid, sid])


# ------------------------------------------------------------------ MINOR 3 / 4: handles
def _run(source: str) -> PolicyRun:
    world = make_world()
    return run_policy(world, source)


def _codes(run: PolicyRun) -> list[str]:
    return [e.code for e in run.errors]


def test_a_row_subscript_with_an_unknown_column_is_a_primitive_error_with_a_hint() -> None:
    run = _run(
        "def policy(ctx, objective):\n    r = ctx.episodes().rows[0]\n    x = r['episode_idd']\n    return ctx.result(items=[])\n"
    )
    assert run.error_class == "PrimitiveError"
    assert _codes(run) == ["UnknownField"]
    assert "episode_id" in (run.errors[0].hint or "")
    assert run.stats.steps > 0


def test_a_row_subscript_with_a_known_column_still_reads_the_cell() -> None:
    run = _run(
        "def policy(ctx, objective):\n    r = ctx.episodes().rows[0]\n    return ctx.result(items=[r['episode_id']])\n"
    )
    assert run.error_class is None


def test_a_row_cannot_be_indexed_by_position_or_iterated() -> None:
    for body in ("x = r[0]", "x = list(r)", "x = dict(r)", "x = [c for c in r]"):
        run = _run(
            f"def policy(ctx, objective):\n    r = ctx.episodes().rows[0]\n    {body}\n    return ctx.result(items=[])\n"
        )
        assert run.error_class == "RuntimeError" and _codes(run) == ["TypeMismatch"], body


@pytest.mark.parametrize("body", ["list(c)", "dict(c)", "[x for x in c]", "tuple(c)"])
def test_a_check_cannot_be_iterated_to_reach_its_fields(body: str) -> None:
    source = (
        "def policy(ctx, objective):\n    r = ctx.episodes().rows[0]\n"
        "    c = ctx.check(r.episode_id, 'outcome_is', 'failure')\n"
        f"    x = {body}\n    return ctx.result(items=[])\n"
    )
    run = _run(source)
    assert _codes(run) == ["TypeMismatch"]


def test_sets_and_tables_are_still_iterable() -> None:
    source = (
        "def policy(ctx, objective):\n    eps = ctx.episodes()\n    n = 0\n    for r in eps:\n        n = n + 1\n"
        "    ids = [r.episode_id for r in eps.rows]\n    t = ctx.table(ctx.group_by(eps, keys=['task_type']), n=ctx.count())\n"
        "    m = len([r for r in t])\n    return ctx.result(items=ids[:2], table=t)\n"
    )
    run = _run(source)
    assert run.error_class is None, run.errors


def test_the_read_surface_digest_is_stable_and_not_part_of_the_frozen_pins() -> None:
    from robosearch.casp.runtime import interpreter_version

    digest = read_surface_sha256()
    assert len(digest) == 64 and digest == read_surface_sha256()
    assert digest[:16] not in interpreter_version()


# ------------------------------------------------------------------ MINOR 5: abandoned threads
SEARCH_POLICY = "def policy(ctx, objective):\n    hits = ctx.search('grasp')\n    return ctx.result(items=hits)\n"


def _abandoned_run(world: World, release: threading.Event) -> PolicyRun:
    fake = FakeRetrieval(world, {}, on_call=lambda _: release.wait(5.0))
    return run_policy(world, SEARCH_POLICY, primitives_extra=fake.extras())


def test_wait_for_abandoned_reports_a_thread_that_still_runs_then_zero_when_it_ends() -> None:
    release = threading.Event()
    world = make_world(budget=default_budget(wall_sec=0.1))
    try:
        run = _abandoned_run(world, release)
        assert run.abandoned_threads_alive == 1
        started = time.monotonic()
        assert wait_for_abandoned(run, 0.1) == 1
        assert time.monotonic() - started < 1.0  # bounded
        release.set()
        assert wait_for_abandoned(run, 2.0) == 0
    finally:
        release.set()


def test_a_run_without_abandoned_calls_has_nothing_to_wait_for() -> None:
    world = make_world()
    run = run_policy(world, "def policy(ctx, objective):\n    return ctx.result(items=[])\n")
    assert run.abandoned_threads == () and wait_for_abandoned(run, 0.0) == 0
