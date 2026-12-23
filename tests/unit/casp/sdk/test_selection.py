"""``quota_select`` and ``coverage``: constraints, determinism, optimality, exact counts."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from robosearch.casp.sdk import (
    CoverageReport,
    EpisodeSet,
    SdkError,
    Table,
)
from robosearch.schemas import EpisodeRecord

from ._fakes import (
    World,
    build_ctx,
    family_params,
    make_episode,
    make_world,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


@pytest.fixture(scope="module")
def ctx(world: World) -> dict[str, Any]:
    return build_ctx(world.env)


def family_of(r: EpisodeRecord) -> str | None:
    value = r.controller_params.get("variation_family_id")
    return value if isinstance(value, str) else None


def style_of(r: EpisodeRecord) -> str:
    return str(r.controller_params["controller_style"])


def robot_of(r: EpisodeRecord) -> str:
    return r.robot_model


def shape_of(r: EpisodeRecord) -> str:
    return str(r.controller_params["target_object"])


def verify(
    records: list[EpisodeRecord],
    chosen: list[str],
    *,
    key: Any,
    per_group: int,
    cap: int | None,
    pool: list[str],
) -> dict[Any, int]:
    """Independent verifier: returns the per-group counts and asserts the hard constraints."""
    by_id = {r.episode_id: r for r in records}
    assert len(set(chosen)) == len(chosen), "duplicates"
    assert set(chosen) <= set(pool), "outside the pool"
    if cap is not None:
        spent = Counter(family_of(by_id[c]) for c in chosen if family_of(by_id[c]) is not None)
        assert all(v <= cap for v in spent.values()), spent
    return dict(Counter(key(by_id[c]) for c in chosen))


# -------------------------------------------------------------------------- quota_select
def test_quota_select_satisfies_quotas_total_and_family_cap(
    world: World, ctx: dict[str, Any]
) -> None:
    pool = ctx["episodes"](outcome="success")
    sel = ctx["quota_select"](pool, by=["style"], per_group=3, total=15, max_per_family=1, seed=7)
    assert isinstance(sel, EpisodeSet)
    counts = verify(
        world.records,
        list(sel.ids),
        key=style_of,
        per_group=3,
        cap=1,
        pool=list(pool.ids),
    )
    assert len(sel) == 15 and all(counts[s] >= 3 for s in ("nominal", "cautious"))
    assert list(sel.ids) == sorted(sel.ids)  # the order of the input
    assert sel.provenance.exhaustive and not sel.provenance.shortfalls
    assert sel.provenance.primitives[-1] == "quota_select"


def test_quota_select_is_deterministic_in_its_seed(world: World, ctx: dict[str, Any]) -> None:
    pool = ctx["episodes"](outcome="success")
    args: dict[str, Any] = {"by": ["shape"], "per_group": 3, "total": 12, "max_per_family": 1}
    a = ctx["quota_select"](pool, seed=1, **args)
    b = ctx["quota_select"](pool, seed=1, **args)
    assert a.ids == b.ids
    other = {ctx["quota_select"](pool, seed=s, **args).ids for s in range(2, 8)}
    assert len(other | {a.ids}) > 1  # the seed matters
    # a second run of the whole process-level construction gives the same answer
    w2 = make_world()
    again = build_ctx(w2.env)["quota_select"](
        build_ctx(w2.env)["episodes"](outcome="success"), seed=1, **args
    )
    assert again.ids == a.ids
    w3 = make_world(seed=5)
    different_env_seed = build_ctx(w3.env)["quota_select"](
        build_ctx(w3.env)["episodes"](outcome="success"), seed=1, **args
    )
    assert len(different_env_seed) == len(a)  # the env seed feeds the generator; same quotas


def test_quota_select_without_total_or_cap(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    sel = ctx["quota_select"](eps, by="robot_model", per_group=4)
    counts = verify(
        world.records,
        list(sel.ids),
        key=robot_of,
        per_group=4,
        cap=None,
        pool=list(eps.ids),
    )
    assert counts == {"franka_panda": 4, "ur5e_2f85": 4}
    nulls = ctx["quota_select"](eps, by=["material"], per_group=2)
    assert Counter(r.get("material") for r in nulls) == Counter({"plastic": 2, "metal": 2, None: 2})


def test_quota_select_reports_shortfalls(world: World, ctx: dict[str, Any]) -> None:
    pool = ctx["episodes"](task_type="stack", outcome="failure")
    sel = ctx["quota_select"](pool, by=["robot_model"], per_group=1000, total=2000)
    assert len(sel) == len(pool)
    joined = " ".join(sel.provenance.shortfalls)
    assert "per_group" in joined and "of total 2000" in joined
    small = ctx["quota_select"](ctx["episodes"](), by=["shape"], per_group=10, total=4)
    assert len(small) == 4 and any("round-robin" in n for n in small.provenance.notes)
    assert not small.provenance.shortfalls
    empty = ctx["quota_select"](
        ctx["episodes"](task_type="none_such"), by=["shape"], per_group=2, total=5
    )
    assert len(empty) == 0 and empty.provenance.shortfalls


def test_quota_select_argument_errors(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    for kwargs in (
        {"per_group": 0},
        {"per_group": True},
        {"per_group": 1, "total": 0},
        {"per_group": 1, "max_per_family": 0},
        {"per_group": 1, "seed": -1},
    ):
        with pytest.raises(SdkError):
            ctx["quota_select"](eps, by=["shape"], **kwargs)
    with pytest.raises(SdkError):
        ctx["quota_select"](ctx["table"](eps, n=ctx["count"]()), by=["shape"], per_group=1)
    with pytest.raises(SdkError) as info:
        ctx["quota_select"](eps, by=["shapee"], per_group=1)
    assert info.value.code == "UnknownField"


def corpus_from(spec: Sequence[tuple[str, str | None]]) -> tuple[World, list[EpisodeRecord]]:
    """Episodes with the given (shape, family) pairs; every episode succeeded."""
    records: list[EpisodeRecord] = []
    for i, (shape, family) in enumerate(spec):
        params: dict[str, Any] = {"target_object": shape}
        if family is not None:
            params.update(family_params(family, "robot_model", i))
        records.append(make_episode(i, success=True, params=params))
    return make_world(records, extra_run_records=0), records


def test_a_family_that_spans_cells_is_spent_where_it_is_needed() -> None:
    # A needs 2: one free + one family; B needs 2: families only. F1, F2, F3 span A and B (cap 1):
    # a feasible assignment gives two families to B and one to A. A greedy "first fit" may not.
    spec = [
        ("A", None),
        ("A", "F1"),
        ("A", "F2"),
        ("A", "F3"),
        ("B", "F1"),
        ("B", "F2"),
        ("B", "F3"),
    ]
    for seed in range(12):
        w, records = corpus_from(spec)
        ctx = build_ctx(w.env)
        sel = ctx["quota_select"](
            ctx["episodes"](), by=["shape"], per_group=2, max_per_family=1, seed=seed
        )
        counts = verify(
            records,
            list(sel.ids),
            key=shape_of,
            per_group=2,
            cap=1,
            pool=[r.episode_id for r in records],
        )
        assert counts == {"A": 2, "B": 2}, (seed, counts)
        assert not sel.provenance.shortfalls


def brute_force_feasible(records: list[EpisodeRecord], per_group: int, cap: int) -> bool:
    ids = [r.episode_id for r in records]
    by_id = {r.episode_id: r for r in records}
    groups = sorted({shape_of(r) for r in records})
    for size in range(len(ids) + 1):
        for combo in itertools.combinations(ids, size):
            spent = Counter(family_of(by_id[c]) for c in combo if family_of(by_id[c]))
            if any(v > cap for v in spent.values()):
                continue
            got = Counter(shape_of(by_id[c]) for c in combo)
            if all(got[g] >= per_group for g in groups):
                return True
    return False


def test_quota_select_is_optimal_against_brute_force_on_small_instances() -> None:
    rng = np.random.default_rng(20261222)
    checked = 0
    for _ in range(60):
        n = int(rng.integers(4, 10))
        shapes = ["ABC"[int(rng.integers(0, 3))] for _ in range(n)]
        pick = [None, None, "F1", "F2", "F3"]
        fams = [pick[int(rng.integers(0, 5))] for _ in range(n)]
        per_group = int(rng.integers(1, 3))
        cap = int(rng.integers(1, 3))
        w, records = corpus_from(list(zip(shapes, fams, strict=True)))
        ctx = build_ctx(w.env)
        sel = ctx["quota_select"](
            ctx["episodes"](),
            by=["shape"],
            per_group=per_group,
            max_per_family=cap,
            seed=int(rng.integers(0, 100)),
        )
        counts = verify(
            records,
            list(sel.ids),
            key=shape_of,
            per_group=per_group,
            cap=cap,
            pool=[r.episode_id for r in records],
        )
        feasible = brute_force_feasible(records, per_group, cap)
        met = all(counts.get(g, 0) >= per_group for g in {shape_of(r) for r in records})
        assert met == feasible, (shapes, fams, per_group, cap, counts)
        assert met == (not sel.provenance.shortfalls)
        checked += 1
    assert checked == 60


def test_quota_select_total_is_maximal_under_the_family_cap() -> None:
    spec = [("A", "F1"), ("A", "F1"), ("B", "F1"), ("B", "F2"), ("B", None)]
    w, records = corpus_from(spec)
    ctx = build_ctx(w.env)
    sel = ctx["quota_select"](
        ctx["episodes"](), by=["shape"], per_group=1, total=5, max_per_family=1
    )
    assert len(sel) == 3  # F1 once, F2 once, the free one
    assert any("of total 5" in s for s in sel.provenance.shortfalls)
    verify(
        records,
        list(sel.ids),
        key=shape_of,
        per_group=1,
        cap=1,
        pool=[r.episode_id for r in records],
    )


# ---------------------------------------------------------------------------- coverage
def test_coverage_counts_are_exact(world: World, ctx: dict[str, Any]) -> None:
    pool = ctx["episodes"](outcome="success")
    sel = ctx["quota_select"](
        pool, by=["shape", "robot_model"], per_group=2, max_per_family=1, seed=3
    )
    report = ctx["coverage"](sel, by=["shape", "robot_model"], targets={"*": 2})
    assert isinstance(report, CoverageReport) and isinstance(report.table, Table)
    expected = Counter(
        (shape_of(r), r.robot_model) for r in world.records if r.episode_id in set(sel.ids)
    )
    universe = {(shape_of(r), r.robot_model) for r in world.records}
    assert report.table.columns == ("shape", "robot_model", "count", "target", "missing_count")
    assert len(report.table) == len(universe)
    for row in report.table:
        key = (str(row.get("shape")), str(row.get("robot_model")))
        assert row.get("count") == expected.get(key, 0)
        assert row.get("target") == 2
        assert row.get("missing_count") == max(0, 2 - expected.get(key, 0))
    assert report.satisfied == (not report.missing) and report.total == len(sel)


def test_coverage_missing_buckets_and_target_forms(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"](task_type="stack")
    report = ctx["coverage"](eps, by=["robot_model"], targets={"*": 10_000, "franka_panda": 1})
    labels = {m.split(":")[0] for m in report.missing}
    assert labels == {"ur5e_2f85"} and not report.satisfied
    assert report.missing[0].endswith("of 10000")
    ok = ctx["coverage"](eps, by="robot_model", targets=1)
    assert ok.satisfied and ok.missing == ()
    # a bucket that no selected episode is in is listed with count 0 (from the whole corpus)
    nobody = ctx["episodes"](task_type="none_such")
    zero = ctx["coverage"](nobody, by=["task_type"], targets=1)
    assert len(zero.missing) == 3 and all(m.endswith("0 of 1") for m in zero.missing)
    # explicit-only labels are included even if the corpus has no such bucket
    extra = ctx["coverage"](eps, by=["task_type", "robot_model"], targets={"lift|franka_panda": 2})
    assert extra.missing == ("lift|franka_panda: 0 of 2",)
    with pytest.raises(SdkError):
        ctx["coverage"](eps, by=["task_type", "robot_model"], targets={"lift": 2})
    with pytest.raises(SdkError):
        ctx["coverage"](eps, by=["task_type"], targets={"*": -1})
    with pytest.raises(SdkError):
        ctx["coverage"](eps, by=["task_type"], targets="many")
    with pytest.raises(SdkError):
        ctx["coverage"](eps, by=["task_type"], targets=True)


def test_coverage_of_a_table_uses_its_own_buckets_and_null_labels(ctx: dict[str, Any]) -> None:
    t = ctx["table"](ctx["group_by"](ctx["episodes"](), ["material"]), n=ctx["count"]())
    report = ctx["coverage"](t, by=["material"], targets={"*": 1, "null": 100})
    assert len(report.table) == 3
    assert report.missing == ("null: 1 of 100",)  # a table row counts once
    capped = ctx["coverage"](ctx["episodes"](), by=["episode_id"], targets=10_000)
    assert len(capped.missing) <= 51 and capped.missing[-1].startswith("... and ")
