"""The SDK against the REAL ``bench-diverse`` catalog, checked against independent DuckDB queries.

Read-only: the catalog Parquet is opened through ``Catalog`` (episode rows) and, independently,
through ``duckdb.connect()`` over the same file; the file's sha256 is checked before and after.
The structure part uses the stored ``annotation.json`` files through a fake backend (the index is
never opened: it takes a writer lock). Skips when the lake is absent. The gold of P8-B1 is NOT
used here (it arrives later); these are plain SQL computations.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import pytest

from robosearch.casp.sdk import SdkEnv, Table
from robosearch.schemas import SegmentDocument, uri_from_local_path
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths

from ._fakes import FakeBackend, build_ctx

pytestmark = pytest.mark.integration

RUN = "bench-diverse"
LAKE = Path(__file__).resolve().parents[4] / "data" / "lake"
PARQUET = LAKE / "catalog" / "episodes.parquet"

if not PARQUET.exists():  # pragma: no cover - depends on the machine
    pytest.skip("the bench-diverse lake is not present", allow_module_level=True)

SHAPE = "json_extract_string(controller_params_json, '$.target_object')"
MATERIAL = "json_extract_string(controller_params_json, '$.material_class')"
STYLE = "json_extract_string(controller_params_json, '$.controller_style')"
FAMILY = "json_extract_string(controller_params_json, '$.variation_family_id')"
AXIS = "json_extract_string(controller_params_json, '$.variation_axis')"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def sql() -> Any:
    con = duckdb.connect()
    con.execute(f"create view ep as select * from read_parquet('{PARQUET}') where run_id = '{RUN}'")

    def run(query: str) -> list[tuple[Any, ...]]:
        return con.execute(query).fetchall()

    return run


@pytest.fixture(scope="module")
def stack() -> Any:
    before = sha256_of(PARQUET)
    catalog = Catalog(LakePaths(root=uri_from_local_path(LAKE)))
    started = time.perf_counter()
    env = SdkEnv.open(catalog, _EmptyStructure(), run_id=RUN)
    load_sec = time.perf_counter() - started
    yield env, build_ctx(env), load_sec
    assert sha256_of(PARQUET) == before, "the catalog Parquet changed: the SDK must be read-only"


class _EmptyStructure:
    def segments_of(self, episode_id: str) -> tuple[SegmentDocument, ...]:
        return ()


def test_snapshot_is_the_run_only_and_loads_quickly(stack: Any, sql: Any) -> None:
    env, ctx, load_sec = stack
    assert env.snapshot.count == sql("select count(*) from ep")[0][0] == len(ctx["episodes"]())
    assert load_sec < 30.0
    print(f"\nsnapshot load: {load_sec:.2f} s for {env.snapshot.count} episodes")


def test_filters_equal_sql(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    want = [
        r[0]
        for r in sql(
            "select episode_id from ep where task_type = 'push_slide' and not task_success "
            "order by episode_id"
        )
    ]
    assert list(ctx["episodes"](task_type="push_slide", outcome="failure").ids) == want
    want2 = [
        r[0]
        for r in sql(
            f"select episode_id from ep where {SHAPE} = 'sphere' and {STYLE} = 'cautious' "
            "and rendered order by episode_id"
        )
    ]
    assert list(ctx["episodes"](shape="sphere", style="cautious", rendered=True).ids) == want2
    in_family = sql(f"select count(*) from ep where {FAMILY} is not null")[0][0]
    assert len(ctx["episodes"](in_family=True)) == in_family > 0
    assert len(ctx["episodes"](in_family=False)) == 6000 - in_family
    modes = [
        r[0]
        for r in sql(
            "select episode_id from ep where failure_mode in ('slip', 'drop') order by episode_id"
        )
    ]
    assert list(ctx["episodes"](failure_mode=["slip", "drop"]).ids) == modes


def test_group_by_table_equals_sql(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    table = ctx["table"](
        ctx["group_by"](ctx["episodes"](), ["task_type", "target_object"]),
        n=ctx["count"](),
        success_rate=ctx["rate"]("task_success"),
        failures=ctx["count_where"]("task_success", False),
        median_duration_sec=ctx["median"]("duration_sec"),
        mean_friction=ctx["mean"]("surface_friction"),
    )
    expected = sql(
        f"select task_type, {SHAPE} as target_object, count(*), avg(task_success::int), "
        "sum((not task_success)::int), median(duration_sec), avg(surface_friction) "
        "from ep group by 1, 2 order by 1, 2"
    )
    got = [tuple(r.values) for r in table]
    assert [g[:2] for g in got] == [e[:2] for e in expected]
    for g, e in zip(got, expected, strict=True):
        assert g[2] == e[2] and g[4] == e[4]
        assert abs(g[3] - e[3]) < 1e-12 and abs(g[5] - e[5]) < 1e-9 and abs(g[6] - e[6]) < 1e-9


def test_null_material_group_equals_sql(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    table = ctx["table"](ctx["group_by"](ctx["episodes"](), ["material"]), n=ctx["count"]())
    expected = sql(f"select {MATERIAL} as m, count(*) from ep group by 1")
    want = {m: n for m, n in expected}
    got = {r.get("material"): r.get("n") for r in table}
    assert got == want and None in got and got[None] > 0
    assert table[len(table) - 1].get("material") is None  # null group last
    print(f"\nnull-material group: {got[None]} episodes")


def test_t7_style_threshold_cells_equal_sql(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    cells = ctx["table"](
        ctx["group_by"](ctx["episodes"](), ["task_type", "target_object"]),
        failures=ctx["count_where"]("task_success", False),
        successes=ctx["count_where"]("task_success", True),
    )
    for column, flag in (("failures", "not task_success"), ("successes", "task_success")):
        for threshold in (5, 30):
            got = [tuple(r.values) for r in ctx["where"](cells, **{f"{column}__lt": threshold})]
            expected = sql(
                f"select task_type, {SHAPE}, sum((not task_success)::int), sum(task_success::int) "
                f"from ep group by 1, 2 having sum(({flag})::int) < {threshold} order by 1, 2"
            )
            assert got == [tuple(e) for e in expected], (column, threshold)
    zero = sql(
        f"select count(*) from (select 1 from ep group by task_type, {SHAPE} "
        "having sum(task_success::int) = 0)"
    )[0][0]
    assert zero > 0  # zero-success cells exist and appear in the table (cells of ALL episodes)
    assert len(ctx["where"](cells, successes=0)) == zero


def test_coverage_counts_equal_sql(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    pool = ctx["episodes"](outcome="success", rendered=True)
    report = ctx["coverage"](pool, by=["task_type", "robot_model"], targets={"*": 12})
    counts = {
        (t, r): n
        for t, r, n in sql(
            "select task_type, robot_model, count(*) from ep "
            "where task_success and rendered group by 1, 2"
        )
    }
    universe = sql("select distinct task_type, robot_model from ep order by 1, 2")
    assert [(r.get("task_type"), r.get("robot_model")) for r in report.table] == [
        tuple(u) for u in universe
    ]
    for r in report.table:
        assert r.get("count") == counts.get((r.get("task_type"), r.get("robot_model")), 0)
    short = [u for u in universe if counts.get(tuple(u), 0) < 12]
    assert len(report.missing) == len(short) and report.satisfied == (not short)


def test_set_level_twins_equal_a_sql_self_join(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    pairs = ctx["twins"](
        ctx["episodes"](outcome="failure"), vary="surface_friction", outcome="success"
    )
    assert isinstance(pairs, Table)
    fam_a = FAMILY.replace("controller_params_json", "a.controller_params_json")
    fam_b = FAMILY.replace("controller_params_json", "b.controller_params_json")
    axis_a = AXIS.replace("controller_params_json", "a.controller_params_json")
    expected = sql(
        "select a.episode_id, b.episode_id, b.surface_friction - a.surface_friction "
        f"from ep a join ep b on {fam_a} = {fam_b} and a.episode_id <> b.episode_id "
        f"where {axis_a} = 'surface_friction' "
        "and not a.task_success and b.task_success order by 1, 2"
    )
    got = [(r.get("episode_id"), r.get("twin_id"), r.get("delta")) for r in pairs]
    assert [(g[0], g[1]) for g in got] == [(e[0], e[1]) for e in expected]
    assert all(abs(g[2] - e[2]) < 1e-9 for g, e in zip(got, expected, strict=True))
    higher = ctx["where"](pairs, delta__gt=0)
    assert len(higher) == sum(1 for e in expected if e[2] > 0) and len(expected) > 0
    robot = ctx["twins"](ctx["episodes"](task_type="pick_and_place"), "robot_model", "opposite")
    assert len(robot) > 0
    wrong_scope = ctx["twins"](ctx["episodes"](task_type="stack"), "surface_friction", "any")
    assert len(wrong_scope) == 0  # stack has no friction families


def test_quota_select_meets_its_constraints_on_the_real_pool(stack: Any, sql: Any) -> None:
    _, ctx, _ = stack
    pool = ctx["episodes"](outcome="success", in_family=True)
    sel = ctx["quota_select"](pool, by=["shape"], per_group=10, total=60, max_per_family=1, seed=7)
    chosen = set(sel.ids)
    fam = dict(sql(f"select episode_id, {FAMILY} from ep"))
    shape = dict(sql(f"select episode_id, {SHAPE} from ep"))
    assert len(chosen) == 60 and chosen <= set(pool.ids)
    assert max(Counter(fam[c] for c in chosen).values()) == 1
    per_shape = Counter(shape[c] for c in chosen)
    pool_shapes = {shape[i] for i in pool.ids}
    short = {s for s in pool_shapes if per_shape[s] < 10}
    reported = {
        line.split(":")[0].removeprefix("group ")
        for line in sel.provenance.shortfalls
        if line.startswith("group")
    }
    assert reported == short  # every unmet quota is reported, nothing else
    families_of_short = {s: len({fam[i] for i in pool.ids if shape[i] == s}) for s in short}
    assert all(per_shape[s] <= families_of_short[s] for s in short)  # the family cap is why
    assert (
        ctx["quota_select"](
            pool, by=["shape"], per_group=10, total=60, max_per_family=1, seed=7
        ).ids
        == sel.ids
    )


def test_ordered_events_equal_the_stored_annotation_files(stack: Any) -> None:
    """``facts`` and ``check(has_events)`` through the structure reader equal a direct reading of
    ``annotation.json`` (concatenated ``event_phase`` tokens in ``start_sec`` order)."""
    env, _, _ = stack
    from robosearch.casp.structure import IndexStructureReader

    sample = [r.values[0] for r in env.snapshot.rows[:: max(1, env.snapshot.count // 40)]][:40]
    docs: list[SegmentDocument] = []
    raw_events: dict[str, list[str]] = {}
    template = {
        "vectors": {"text_emb": [0.1, 0.2], "motion_sensor_emb_canonical": [0.1, 0.2]},
        "uris": {"zarr_uri": "file:///data/lake/x/telemetry.zarr"},
    }
    for eid_ in sample:
        path = LAKE / "episodes" / str(eid_) / "annotation.json"
        if not path.exists():
            continue
        segments = json.loads(path.read_text())["segments"]
        phases = sorted(
            (s for s in segments if s["segment_type"] == "event_phase"),
            key=lambda s: (s["start_sec"], s["segment_id"]),
        )
        raw_events[str(eid_)] = [t for s in phases for t in s["event_sequence_tokens"].split()]
        docs.extend(SegmentDocument.model_validate({**s, **template}) for s in segments)
    if len(raw_events) < 5:
        pytest.skip("annotation files are not present")
    env2 = SdkEnv.open(env.catalog, IndexStructureReader(FakeBackend(docs)), run_id=RUN)
    ctx2 = build_ctx(env2)
    started = time.perf_counter()
    for eid_, events in raw_events.items():
        row = ctx2["facts"](eid_)
        assert row.get("events") == " ".join(events[:30]) and row.get("n_events") == len(events)
        if len(events) >= 2:
            pattern = [events[0], events[-1]]
            assert ctx2["check"](eid_, "has_events", pattern).passed
            reverse = [events[-1], events[0]]
            expected = _is_subsequence(reverse, events)
            assert ctx2["check"](eid_, "has_events", reverse).passed == expected
    per = (time.perf_counter() - started) / len(raw_events)
    print(f"\nfacts + 2 checks over a fake structure backend: {per * 1000:.2f} ms per episode")


def _is_subsequence(pattern: list[str], events: list[str]) -> bool:
    it = iter(events)
    return all(any(tok == e for e in it) for tok in pattern)


def test_per_primitive_latency_on_the_real_snapshot(stack: Any) -> None:
    _, ctx, load_sec = stack
    timings: dict[str, float] = {}

    def clock(name: str, fn: Any) -> Any:
        started = time.perf_counter()
        out = fn()
        timings[name] = (time.perf_counter() - started) * 1000
        return out

    eps = clock("episodes()", lambda: ctx["episodes"]())
    clock(
        "episodes(filters)", lambda: ctx["episodes"](task_type="pick_and_place", outcome="failure")
    )
    groups = clock(
        "group_by(3 keys)", lambda: ctx["group_by"](eps, ["task_type", "shape", "style"])
    )
    clock(
        "table(5 aggregates)",
        lambda: ctx["table"](
            groups,
            n=ctx["count"](),
            r=ctx["rate"]("task_success"),
            f=ctx["count_where"]("task_success", False),
            m=ctx["median"]("duration_sec"),
            a=ctx["mean"]("surface_friction"),
        ),
    )
    clock("where", lambda: ctx["where"](eps, surface_friction__gte=0.5, task_success=True))
    clock("sort", lambda: ctx["sort"](eps, ["surface_friction", "duration_sec"]))
    fails = ctx["episodes"](outcome="failure")
    clock("twins(set-level)", lambda: ctx["twins"](fails, "surface_friction", "success"))
    clock(
        "quota_select",
        lambda: ctx["quota_select"](
            eps, by=["shape", "robot_model"], per_group=10, max_per_family=1, seed=1
        ),
    )
    clock("coverage", lambda: ctx["coverage"](eps, by=["task_type", "robot_model"], targets=10))
    clock("check(set, outcome_is)", lambda: ctx["check"](eps, "outcome_is", "success"))
    print(
        f"\nsnapshot load {load_sec * 1000:.0f} ms; "
        + "; ".join(f"{k} {v:.1f} ms" for k, v in timings.items())
    )
    assert max(timings.values()) < 5000
    assert statistics.fmean(timings.values()) < 1000
