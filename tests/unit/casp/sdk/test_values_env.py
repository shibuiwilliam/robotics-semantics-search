"""Value types, the snapshot pin, the run-level caveat accumulator and the meter."""

from __future__ import annotations

import hashlib
import math

import pytest

from robosearch.casp.sdk import (
    ATTRIBUTES,
    Aggregate,
    CoverageReport,
    EpisodeSet,
    Groups,
    Meter,
    NullMeter,
    Provenance,
    Row,
    RunProvenance,
    SdkEnv,
    SdkError,
    SegmentSet,
    Table,
    make_table,
    read_attribute,
)
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    CAVEAT_CODES,
    EPISODE_FIELDS,
    Check,
    Evidence,
    PolicyResult,
    ResultTable,
    canonical_json_bytes,
)

from ._fakes import RUN_ID, build_ctx, eid, make_episode, make_world

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------------------ snapshot
def test_the_snapshot_digest_is_the_sha256_of_the_canonical_records() -> None:
    w = make_world()
    mine = [r for r in w.records]
    h = hashlib.sha256()
    for rec in sorted(mine, key=lambda r: r.episode_id):
        h.update(canonical_json_bytes(rec.model_dump(mode="json")) + b"\n")
    assert w.env.snapshot.sha256 == h.hexdigest()
    assert w.env.snapshot.count == len(mine) == 72
    assert w.env.snapshot.rows[0].columns == EPISODE_FIELDS


def test_recheck_passes_when_unchanged_and_refuses_a_changed_catalog() -> None:
    w = make_world()
    w.env.recheck()
    w.catalog.records.append(make_episode(500))
    w.catalog.records.sort(key=lambda r: r.episode_id)
    with pytest.raises(SdkError) as info:
        w.env.recheck()
    assert info.value.code == "SnapshotChanged" and "72 -> 73" in info.value.message
    # a change that keeps the count but alters a row is caught by the digest
    w2 = make_world()
    victim = w2.catalog.records[3]
    w2.catalog.records[3] = victim.model_copy(update={"duration_sec": victim.duration_sec + 1.0})
    with pytest.raises(SdkError):
        w2.env.recheck()


def test_other_runs_never_enter_the_snapshot_and_an_empty_run_is_fine() -> None:
    w = make_world(extra_run_records=9)
    assert w.env.snapshot.count == 72 and w.env.snapshot.row(eid(1000)) is None
    empty = SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id="no-such-run")
    ctx = build_ctx(empty)
    assert len(ctx["episodes"]()) == 0
    assert ctx["table"](ctx["episodes"](), n=ctx["count"]())[0].get("n") == 0


def test_snapshot_rows_are_the_documented_fields() -> None:
    w = make_world()
    row = w.env.snapshot.row(eid(0))
    assert row is not None
    d = row.as_dict()
    rec = next(r for r in w.records if r.episode_id == eid(0))
    assert d["shape"] == rec.controller_params["target_object"]
    assert d["style"] == rec.controller_params["controller_style"]
    assert d["variation_family_id"] == "fam-f1" and d["variation_axis"] == "surface_friction"
    assert d["variation_member"] == 0 and d["in_family"] is True
    assert d["failure_mode"] == rec.failure_mode.value and d["ctrl_mode"] == rec.ctrl_mode.value
    plain = w.env.snapshot.row(eid(20))
    assert (
        plain is not None
        and plain.get("in_family") is False
        and plain.get("variation_axis") is None
    )


def test_rng_is_a_pure_function_of_the_seeds() -> None:
    w = make_world(seed=3)
    a = w.env.rng_for(5).integers(0, 10**9, 4).tolist()
    b = w.env.rng_for(5).integers(0, 10**9, 4).tolist()
    c = w.env.rng_for(6).integers(0, 10**9, 4).tolist()
    d = make_world(seed=4).env.rng_for(5).integers(0, 10**9, 4).tolist()
    assert a == b and a != c and a != d
    with pytest.raises(SdkError):
        SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id=RUN_ID, seed=-1)


def test_pins_default_to_an_unpinned_placeholder_and_follow_the_host_when_given() -> None:
    w = make_world()
    assert w.env.pins.catalog_run_id == RUN_ID and w.env.pins.index_manifest_hash == "0" * 64
    from robosearch.schemas import EvidencePins

    real = EvidencePins(
        index_manifest_hash="a" * 64, catalog_run_id=RUN_ID, corpus_fingerprint="fp"
    )
    pinned = SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id=RUN_ID, pins=real)
    assert pinned.pins == real


# ----------------------------------------------------------------------- run-level caveats
def test_a_non_exhaustive_call_puts_the_caveat_into_the_run_forever() -> None:
    acc = RunProvenance()
    assert acc.caveats() == () and not acc.non_exhaustive_called
    acc.note_call("episodes", exhaustive=True)
    assert acc.caveats() == ()
    acc.note_call("search", exhaustive=False)
    acc.note_call("similar", exhaustive=False)
    acc.note_call("search", exhaustive=False)
    (caveat,) = acc.caveats()
    assert caveat.code == "non_exhaustive_search" and caveat.primitives == ("search", "similar")
    assert "capped" in caveat.text and "recall is not guaranteed" in caveat.text
    acc.note_within_post_filter()
    acc.note_filter_after_nms()
    acc.note_output_truncated()
    codes = [c.code for c in acc.caveats()]
    assert codes == [c for c in CAVEAT_CODES if c in codes] and len(codes) == 4
    # the texts fit PolicyResult's rule: every caveat text appears in `unresolved`
    result = PolicyResult(
        satisfied=False,
        termination_reason="no_results",
        trace_id="t",
        unresolved=tuple(c.text for c in acc.caveats()),
        caveats=acc.caveats(),
    )
    assert len(result.caveats) == 4


# --------------------------------------------------------------------------------- values
def test_provenance_chain_merge_and_caps() -> None:
    p = Provenance(("episodes",))
    assert p.then("where").primitives == ("episodes", "where") and p.then("episodes") is p
    long = Provenance()
    for i in range(40):
        long = long.then(f"p{i}")
    assert len(long.primitives) == 16
    merged = Provenance.merge(
        [Provenance(("a",), True, None, ("n1",)), Provenance(("b",), False, 200, ("n1", "n2"))],
        "union",
    )
    assert merged.primitives == ("a", "b", "union") and not merged.exhaustive
    assert merged.capped_at == 200 and merged.notes == ("n1", "n2")
    noted = Provenance()
    for i in range(20):
        noted = noted.with_notes(str(i) + "x" * 500)
    assert len(noted.notes) == 8 and all(len(n) <= 240 for n in noted.notes)
    assert Provenance().with_notes("a").with_notes("a").notes == ("a",)


def test_make_table_validates() -> None:
    p = Provenance()
    assert make_table(["a", "b"], [(1, None), ("x", 2.5)], p).columns == ("a", "b")
    for cols, rows in (
        ([], []),
        (["a", "a"], []),
        (["A"], []),
        (["1a"], []),
        (["a"], [(1, 2)]),
        (["a"], [(math.nan,)]),
        (["a"], [(math.inf,)]),
    ):
        with pytest.raises(SdkError):
            make_table(cols, rows, p)
    with pytest.raises(SdkError) as info:
        make_table(["a"], [(0,)] * 20_001, p)
    assert info.value.code == "RowCap"
    t = make_table(["a", "b"], [(1, "x"), (2, None)], p)
    assert isinstance(t.to_result_table(), ResultTable)
    assert t.column("a") == (1, 2) and t[1].get("b") is None and len(list(t)) == 2
    with pytest.raises(SdkError):
        t.column("c")


def test_rows_are_immutable_values() -> None:
    r = Row(("a", "b"), (1, "x"))
    with pytest.raises(AttributeError):
        r.values = (2, "y")  # type: ignore[misc]
    d = r.as_dict()
    d["a"] = 99
    assert r.get("a") == 1 and r["b"] == "x" and r.has("a") and not r.has("z") and len(r) == 2
    assert not Row((), ()) and bool(r)
    with pytest.raises(SdkError) as info:
        r.get("c")
    assert info.value.code == "UnknownField"


def test_read_attribute_resolves_only_the_allow_listed_names() -> None:
    w = make_world()
    ctx = build_ctx(w.env)
    eps = ctx["episodes"](family="fam-f1")
    assert read_attribute(eps, "ids") == eps.ids and isinstance(read_attribute(eps, "ids"), tuple)
    assert read_attribute(eps, "exhaustive") is True and read_attribute(eps, "capped_at") is None
    assert read_attribute(eps, "rows") == eps.rows and read_attribute(eps, "shortfalls") == ()
    t = ctx["table"](ctx["group_by"](eps, ["task_type"]), n=ctx["count"]())
    assert read_attribute(t, "columns") == ("task_type", "n")
    assert t.rows == read_attribute(t, "rows") and len(t.rows) == 1
    groups = ctx["group_by"](eps, ["task_type"])
    assert read_attribute(groups, "keys") == ("task_type",) and read_attribute(groups, "size") == 1
    assert read_attribute(ctx["count"](), "kind") == "count"
    report = ctx["coverage"](eps, by=["robot_model"], targets=1)
    assert isinstance(report, CoverageReport)
    assert (
        read_attribute(report, "satisfied") == report.satisfied
        and read_attribute(report, "total") == 3
    )
    assert read_attribute(report, "missing") == report.missing
    assert isinstance(read_attribute(report, "table"), Table)
    check = ctx["check"](eid(0), "outcome_is", "failure")
    assert (
        read_attribute(check, "passed") is True
        and read_attribute(check, "predicate") == "outcome_is"
    )
    ev = ctx["evidence"](eid(0), "c", [check])
    assert read_attribute(ev, "contradicted") is False and read_attribute(ev, "claim") == "c"
    row = ctx["facts"](eid(0))
    assert read_attribute(row, "episode_id") == eid(0)
    for obj, name in (
        (eps, "__class__"),
        (eps, "_x"),
        (eps, "rows_"),
        (row, "__dict__"),
        (check, "args"),
        (5, "real"),
        (None, "x"),
        ("text", "upper"),
    ):
        with pytest.raises(SdkError):
            read_attribute(obj, name)


def test_the_attribute_table_covers_every_handle_type() -> None:
    assert set(ATTRIBUTES) == {
        Row,
        EpisodeSet,
        SegmentSet,
        Table,
        Groups,
        Aggregate,
        CoverageReport,
        Check,
        Evidence,
    }
    assert "task_success" in ATTRIBUTES[Row] and "rows" in ATTRIBUTES[Table]
    assert all(not n.startswith("_") for names in ATTRIBUTES.values() for n in names)


# -------------------------------------------------------------------------------- meter
def test_null_meter_is_a_meter_and_charges_nothing() -> None:
    m = NullMeter()
    assert isinstance(m, Meter)
    m.charge_call("cheap")
    m.charge_rows(5)
    m.check_deadline()


def test_a_meter_that_raises_stops_the_primitive_and_is_not_swallowed() -> None:
    class Exhausted(Exception):
        pass

    class Tripwire:
        def __init__(self, after: int) -> None:
            self.left = after

        def charge_call(self, cost_class: str) -> None:
            self.left -= 1
            if self.left < 0:
                raise Exhausted(cost_class)

        def charge_rows(self, n: int) -> None:
            return None

        def check_deadline(self) -> None:
            return None

    w = make_world()
    env = SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id=RUN_ID, meter=Tripwire(2))
    ctx = build_ctx(env)
    ctx["episodes"]()
    ctx["episodes"]()
    with pytest.raises(Exhausted):
        ctx["episodes"]()
    # a structure read charges its own call, so a run that is out of calls cannot read events
    env2 = SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id=RUN_ID, meter=Tripwire(1))
    with pytest.raises(Exhausted):
        build_ctx(env2)["facts"](eid(0))
    assert w.backend.recalls == []  # the charge came before the read
