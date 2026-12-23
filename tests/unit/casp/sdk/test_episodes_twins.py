"""``episodes``, ``twins``, ``facts``, ``segments_of``, ``episode_of`` against independent
computations on the synthetic corpus (plain Python over the same records)."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from robosearch.casp.sdk import (
    EpisodeSet,
    Provenance,
    Row,
    SdkEnv,
    SdkError,
    SegmentSet,
    Table,
    read_attribute,
)
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import EPISODE_FILTER_NAMES, TWINS_VARY_AXES, EpisodeRecord

from ._fakes import (
    FAMILIES,
    OTHER_RUN,
    RUN_ID,
    World,
    build_ctx,
    eid,
    make_episode,
    make_payload,
    make_segment_doc,
    make_world,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


def ids(x: EpisodeSet) -> list[str]:
    return list(x.ids)


def ref(records: list[EpisodeRecord], pred: Pred) -> list[str]:
    return [r.episode_id for r in records if pred(r)]


def param(r: EpisodeRecord, key: str) -> object:
    return r.controller_params.get(key)


# ------------------------------------------------------------------------------- episodes
def test_the_snapshot_is_run_scoped_and_read_once(world: World) -> None:
    ctx = build_ctx(world.env)
    everything = ctx["episodes"]()
    assert isinstance(everything, EpisodeSet)
    assert len(everything) == 72
    assert all(OTHER_RUN not in str(r.get("run_id")) for r in everything)
    ctx["episodes"](robot_model="franka_panda")
    ctx["facts"](eid(1))
    assert world.catalog.query_calls == 1 and world.catalog.get_calls == 0
    assert world.env.snapshot.count == 72
    assert len(world.env.snapshot.sha256) == 64


def test_the_snapshot_row_cap_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    w = make_world()
    monkeypatch.setattr("robosearch.casp.sdk.env.MAX_ROWS", 10)
    with pytest.raises(SdkError) as info:
        SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id=RUN_ID)
    assert info.value.code == "RowCap"
    with pytest.raises(SdkError):
        SdkEnv.open(w.catalog, IndexStructureReader(w.backend), run_id="")


Pred = Callable[[EpisodeRecord], bool]
CASES: list[tuple[dict[str, object], Pred]] = [
    ({"task_type": "stack"}, lambda r: r.task_type == "stack"),
    ({"robot_model": "ur5e_2f85"}, lambda r: r.robot_model == "ur5e_2f85"),
    ({"shape": "sphere"}, lambda r: param(r, "target_object") == "sphere"),
    ({"material": "metal"}, lambda r: param(r, "material_class") == "metal"),
    ({"style": "cautious"}, lambda r: param(r, "controller_style") == "cautious"),
    ({"outcome": "success"}, lambda r: r.task_success),
    ({"outcome": "failure"}, lambda r: not r.task_success),
    ({"outcome": "any"}, lambda r: True),
    ({"failure_mode": "slip"}, lambda r: r.failure_mode.value == "slip"),
    (
        {"failure_mode": ["slip", "timeout"]},
        lambda r: r.failure_mode.value in ("slip", "timeout"),
    ),
    ({"rendered": True}, lambda r: r.rendered),
    ({"rendered": False}, lambda r: not r.rendered),
    ({"family": "fam-f1"}, lambda r: param(r, "variation_family_id") == "fam-f1"),
    (
        {"family": ["fam-f1", "fam-r2"]},
        lambda r: param(r, "variation_family_id") in ("fam-f1", "fam-r2"),
    ),
    ({"in_family": True}, lambda r: param(r, "variation_family_id") is not None),
    ({"in_family": False}, lambda r: param(r, "variation_family_id") is None),
    (
        {"task_type": ["pick_and_place", "push_slide"], "outcome": "failure", "shape": "box"},
        lambda r: (
            r.task_type in ("pick_and_place", "push_slide")
            and not r.task_success
            and param(r, "target_object") == "box"
        ),
    ),
]


@pytest.mark.parametrize(("kwargs", "pred"), CASES)
def test_episode_filters_equal_a_plain_computation(
    world: World, kwargs: dict[str, object], pred: Pred
) -> None:
    ctx = build_ctx(world.env)
    got = ctx["episodes"](**kwargs)
    assert isinstance(got, EpisodeSet)
    assert ids(got) == ref(world.records, pred)
    assert got.provenance.exhaustive and got.provenance.capped_at is None
    assert got.provenance.primitives == ("episodes",)


def test_every_filter_name_is_accepted_and_nothing_else(world: World) -> None:
    ctx = build_ctx(world.env)
    for name in EPISODE_FILTER_NAMES:
        value: object = (
            True if name in ("rendered", "in_family") else "any" if name == "outcome" else "x"
        )
        if name == "failure_mode":
            value = "slip"
        ctx["episodes"](**{name: value})
    with pytest.raises(SdkError) as info:
        ctx["episodes"](robot="franka_panda")
    assert info.value.code == "UnknownArgument"
    assert info.value.hint is not None and "robot_model" in info.value.hint


def test_unknown_values_are_empty_with_a_note_or_a_vocabulary_error(world: World) -> None:
    ctx = build_ctx(world.env)
    empty = ctx["episodes"](task_type="push")
    assert isinstance(empty, EpisodeSet) and len(empty) == 0
    assert any("push_slide" in note for note in empty.provenance.notes)
    with pytest.raises(SdkError) as info:
        ctx["episodes"](failure_mode="slipp")
    assert info.value.code == "UnknownValue" and "slip" in (info.value.hint or "")
    with pytest.raises(SdkError):
        ctx["episodes"](outcome="won")
    with pytest.raises(SdkError):
        ctx["episodes"](rendered="yes")
    with pytest.raises(SdkError):
        ctx["episodes"](task_type=3)


def test_null_material_rows_exist_and_are_not_dropped(world: World) -> None:
    ctx = build_ctx(world.env)
    rows = ctx["episodes"]()
    assert isinstance(rows, EpisodeSet)
    expected = sum(1 for r in world.records if "material_class" not in r.controller_params)
    assert expected > 0
    assert sum(1 for r in rows if r.get("material") is None) == expected
    assert rows[0].get("in_family") is True  # episode 0 is in fam-f1


def test_charging_and_provenance_chain(world: World) -> None:
    w = make_world()
    ctx = build_ctx(w.env)
    before = len(w.meter.calls)
    ctx["episodes"](outcome="failure")
    assert w.meter.calls[before:] == ["cheap"]
    assert w.meter.deadline_checks >= 1 and w.meter.rows > 0


# --------------------------------------------------------------------------------- twins
def families() -> dict[str, tuple[str, tuple[int, ...]]]:
    return {f: (a, ids_) for f, a, ids_ in FAMILIES}


def ref_twins(world: World, anchor: int, vary: str, relation: str) -> list[str]:
    by_id = {r.episode_id: r for r in world.records}
    a = by_id[eid(anchor)]
    fam = param(a, "variation_family_id")
    if fam is None or param(a, "variation_axis") != vary:
        return []
    out: list[str] = []
    for r in world.records:
        if r.episode_id == a.episode_id or param(r, "variation_family_id") != fam:
            continue
        same = r.task_success == a.task_success
        if (
            relation == "any"
            or (relation == "same" and same)
            or (relation == "opposite" and not same)
            or (relation == "success" and r.task_success)
            or (relation == "failure" and not r.task_success)
        ):
            out.append(r.episode_id)
    return out


@pytest.mark.parametrize("relation", ["same", "opposite", "any", "success", "failure"])
@pytest.mark.parametrize("anchor", [0, 1, 6, 12, 2, 9, 4, 11, 20])
def test_single_episode_twins_match_the_family_semantics(
    world: World, anchor: int, relation: str
) -> None:
    ctx = build_ctx(world.env)
    axis = "surface_friction" if anchor in (0, 1, 6, 12, 7) else "robot_model"
    for vary in TWINS_VARY_AXES:
        got = ctx["twins"](eid(anchor), vary, relation)
        assert isinstance(got, EpisodeSet)
        assert ids(got) == ref_twins(world, anchor, vary, relation), (anchor, vary, relation)
    assert axis  # the loop above includes the right axis and every wrong one (empty result)


def test_twins_accepts_a_row_and_keywords(world: World) -> None:
    ctx = build_ctx(world.env)
    row = ctx["episodes"](family="fam-f1")[0]  # type: ignore[index]
    got = ctx["twins"](row, vary="surface_friction", outcome="opposite")
    assert ids(got) == [eid(6)]  # type: ignore[arg-type]


def test_twins_with_an_axis_the_scenario_lacks_is_empty_with_a_census_note(world: World) -> None:
    ctx = build_ctx(world.env)
    got = ctx["twins"](eid(0), "object_mass_kg", "any")
    assert isinstance(got, EpisodeSet) and len(got) == 0
    assert any("lift_and_hold_with_disturbance" in n for n in got.provenance.notes)
    nobody = ctx["twins"](eid(20), "surface_friction")  # no family at all
    assert len(nobody) == 0  # type: ignore[arg-type]
    absent = ctx["twins"]("01JD8Z3X6QK4M7N9P2R5T89999", "robot_model")
    assert len(absent) == 0  # type: ignore[arg-type]


def test_twins_rejects_bad_vocabulary(world: World) -> None:
    ctx = build_ctx(world.env)
    with pytest.raises(SdkError) as info:
        ctx["twins"](eid(0), "friction", "any")
    assert info.value.code == "UnknownValue" and "surface_friction" in (info.value.hint or "")
    with pytest.raises(SdkError):
        ctx["twins"](eid(0), "surface_friction", "better")
    with pytest.raises(SdkError):
        ctx["twins"](42, "surface_friction")


def test_set_level_twins_returns_pairs_with_deltas(world: World) -> None:
    ctx = build_ctx(world.env)
    fails = ctx["episodes"](outcome="failure")
    pairs = ctx["twins"](fails, vary="surface_friction", outcome="success")
    assert isinstance(pairs, Table)
    assert pairs.columns[:3] == ("episode_id", "twin_id", "axis")
    expected: list[tuple[str, str]] = []
    for r in world.records:
        if r.task_success:
            continue
        for t in ref_twins(world, int(r.episode_id[-4:]), "surface_friction", "success"):
            expected.append((r.episode_id, t))
    assert [(p.get("episode_id"), p.get("twin_id")) for p in pairs] == expected
    higher = [p for p in pairs if float(p.get("delta") or 0.0) > 0]
    # ep 0 (0.3, failure) -> ep 6 (0.5, success): +0.2 ; ep 12 (0.7, failure) -> ep 6: -0.2
    assert [(p.get("episode_id"), p.get("twin_id")) for p in higher] == [(eid(0), eid(6))]
    assert pairs.provenance.exhaustive


def test_set_level_twins_over_a_table_column(world: World) -> None:
    ctx = build_ctx(world.env)
    pairs = ctx["twins"](ctx["episodes"](family="fam-r1"), "robot_model", "any")
    again = ctx["twins"](pairs, "robot_model", "any")  # a table with episode_id works too
    assert isinstance(pairs, Table) and isinstance(again, Table)
    assert len(pairs) == 2 and len(again) == 2


# ---------------------------------------------------------------------------------- facts
def test_facts_of_one_episode_reads_the_ordered_events(world: World) -> None:
    ctx = build_ctx(world.env)
    row = ctx["facts"](eid(0))
    assert isinstance(row, Row)
    assert row.get("episode_id") == eid(0)
    assert (
        row.get("events") == "CONTACT_START GRASP_ACQUIRED TANGENTIAL_SLIP GRASP_LOSS OBJECT_DROP"
    )
    assert row.get("n_events") == 5
    assert row.get("task_success") is False and row.get("variation_family_id") == "fam-f1"
    again = ctx["facts"](row)  # a row works too
    assert isinstance(again, Row) and again == row


def test_facts_of_an_absent_episode_is_a_null_row_not_an_error(world: World) -> None:
    ctx = build_ctx(world.env)
    row = ctx["facts"]("01JD8Z3X6QK4M7N9P2R5T89999")
    assert isinstance(row, Row)
    assert row.get("episode_id") == "01JD8Z3X6QK4M7N9P2R5T89999"
    assert row.get("surface_friction") is None and row.get("events") is None
    other_run = ctx["facts"](eid(1000))  # an episode of another run is absent in this run
    assert isinstance(other_run, Row) and other_run.get("task_type") is None


def test_set_level_facts_defaults_to_no_event_read(world: World) -> None:
    w = make_world()
    ctx = build_ctx(w.env)
    table = ctx["facts"](ctx["episodes"](task_type="stack"))
    assert isinstance(table, Table) and len(table) > 0
    assert set(table.column("events")) == {None} and not w.backend.recalls
    with_events = ctx["facts"](ctx["take"](ctx["episodes"](), 3), events=True)
    assert isinstance(with_events, Table)
    assert len(w.backend.recalls) == 3 and all(e is not None for e in with_events.column("events"))


def test_facts_lists_at_most_thirty_tokens_but_counts_all() -> None:
    long_tokens = [
        " ".join(["CONTACT_START", "CONTACT_END"] * 10),
        " ".join(["GRASP_LOSS"] * 10),
        "OBJECT_DROP",
    ]
    from robosearch.casp.sdk import SdkEnv
    from robosearch.casp.structure import IndexStructureReader

    from ._fakes import FakeBackend, FakeCatalog, default_structure

    rec = make_episode(7)
    backend = FakeBackend(default_structure(rec.episode_id, long_tokens))
    env = SdkEnv.open(FakeCatalog([rec]), IndexStructureReader(backend), run_id=RUN_ID)
    row = build_ctx(env)["facts"](rec.episode_id)
    assert isinstance(row, Row)
    assert row.get("n_events") == 31 and len(str(row.get("events")).split()) == 30


def test_structure_is_read_once_per_episode(world: World) -> None:
    w = make_world()
    ctx = build_ctx(w.env)
    ctx["facts"](eid(0))
    ctx["facts"](eid(0))
    ctx["check"](eid(0), "has_events", ["GRASP_LOSS"])
    ctx["segments_of"](eid(0))
    assert len(w.backend.recalls) == 1 and len(w.backend.fetches) == 1
    assert w.meter.calls.count("moderate") == 2  # one structure read + the segments_of call itself


# ----------------------------------------------------------------------------- segments_of
def test_segments_of_returns_structure_rows_by_start_time(world: World) -> None:
    ctx = build_ctx(world.env)
    table = ctx["segments_of"](eid(0))
    assert isinstance(table, Table)
    assert table.columns == (
        "segment_id",
        "episode_id",
        "segment_type",
        "start_sec",
        "end_sec",
        "phase_label",
        "events",
    )
    starts = [float(r.get("start_sec") or 0.0) for r in table]
    assert starts == sorted(starts) and len(table) == 4
    first = table[0]
    assert first.get("segment_id") == f"{eid(0)}:event_phase:000"
    assert first.get("start_sec") == 0.0 and first.get("end_sec") == 3.0
    assert (
        first.get("phase_label") == "APPROACH"
        and first.get("events") == "CONTACT_START GRASP_ACQUIRED"
    )
    only = ctx["segments_of"](eid(0), types="event_phase")
    assert len(only) == 3  # type: ignore[arg-type]
    with pytest.raises(SdkError):
        ctx["segments_of"](eid(0), types=["daily"])


def test_segments_of_an_absent_episode_is_empty_and_reads_nothing() -> None:
    w = make_world()
    ctx = build_ctx(w.env)
    for absent in ("01JD8Z3X6QK4M7N9P2R5T89999", eid(1000)):
        table = ctx["segments_of"](absent)
        assert isinstance(table, Table) and len(table) == 0
    assert not w.backend.recalls


def test_set_level_segments_of_concatenates_in_set_order(world: World) -> None:
    ctx = build_ctx(world.env)
    table = ctx["segments_of"](ctx["episodes"](family="fam-f2"))
    assert isinstance(table, Table)
    assert [r.get("episode_id") for r in table] == [eid(1)] * 4 + [eid(7)] * 4


# ---------------------------------------------------------------------------- episode_of
def test_episode_of_resolves_ids_rows_and_segment_sets(world: World) -> None:
    ctx = build_ctx(world.env)
    seg_id = f"{eid(6)}:event_phase:001"
    from_id = ctx["episode_of"](seg_id)
    assert isinstance(from_id, Row) and from_id.get("episode_id") == eid(6)
    from_row = ctx["episode_of"](ctx["segments_of"](eid(12))[0])  # type: ignore[index]
    assert isinstance(from_row, Row) and from_row.get("episode_id") == eid(12)
    absent = ctx["episode_of"](f"{eid(1000)}:event_phase:000")
    assert isinstance(absent, Row) and absent.get("episode_id") == eid(1000)
    assert absent.get("task_type") is None
    docs = [
        make_segment_doc(eid(6), "event_phase", 0, 0.0, 3.0, "CONTACT_START", "APPROACH"),
        make_segment_doc(eid(6), "event_phase", 1, 3.0, 6.0, "GRASP_LOSS", "APPROACH"),
        make_segment_doc(eid(12), "event_phase", 0, 0.0, 3.0, "CONTACT_START", "APPROACH"),
        make_segment_doc(eid(1000), "event_phase", 0, 0.0, 3.0, "CONTACT_START", "APPROACH"),
    ]
    hits = SegmentSet.build(
        [make_payload(d) for d in docs],
        nms_clean=True,
        provenance=Provenance(("search",), exhaustive=False, capped_at=200),
    )
    episodes_of_hits = ctx["episode_of"](hits)
    assert isinstance(episodes_of_hits, EpisodeSet)
    assert ids(episodes_of_hits) == [eid(6), eid(12)]  # first appearance, the other run's absent
    assert (
        not episodes_of_hits.provenance.exhaustive and episodes_of_hits.provenance.capped_at == 200
    )
    assert any("not in the run" in n for n in episodes_of_hits.provenance.notes)
    seg_row = hits[1]
    assert seg_row.get("segment_id") == f"{eid(6)}:event_phase:001" and seg_row.get("rank") == 2
    assert ctx["episode_of"](seg_row).get("episode_id") == eid(6)  # type: ignore[union-attr]


def test_a_policy_cannot_read_what_is_not_an_attribute(world: World) -> None:
    ctx = build_ctx(world.env)
    row = ctx["facts"](eid(0))
    assert read_attribute(row, "task_type") == "pick_and_place"
    with pytest.raises(SdkError):
        read_attribute(row, "__class__")
    with pytest.raises(SdkError) as info:
        read_attribute(row, "task_typ")
    assert info.value.code == "UnknownField" and "task_type" in (info.value.hint or "")
