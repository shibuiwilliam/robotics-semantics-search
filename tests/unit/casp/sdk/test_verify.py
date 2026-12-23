"""``check`` (the closed predicates) and ``evidence`` against hand-computed event sequences."""

from __future__ import annotations

from typing import Any

import pytest

from robosearch.casp.sdk import SdkError, Table
from robosearch.casp.sdk.verify import ordered_subsequence, phrase_match
from robosearch.schemas import CHECK_PREDICATES, Check, Evidence, EvidencePins

from ._fakes import RUN_ID, World, build_ctx, eid, make_world

pytestmark = pytest.mark.unit

# episode event sequences of the fixture (see _fakes.EVENTS):
#   0: CONTACT_START GRASP_ACQUIRED | TANGENTIAL_SLIP | GRASP_LOSS OBJECT_DROP
#   3: CONTACT_START | GRASP_ACQUIRED GRASP_LOSS | (none)
#   5: GRASP_LOSS | GRASP_ACQUIRED | OBJECT_DROP
#   6: CONTACT_START GRASP_ACQUIRED | (none) | CONTACT_END


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


@pytest.fixture(scope="module")
def ctx(world: World) -> dict[str, Any]:
    return build_ctx(world.env)


def passed(ctx: dict[str, Any], who: object, *tokens: str, **kw: Any) -> bool:
    c = ctx["check"](who, "has_events", list(tokens), **kw)
    assert isinstance(c, Check)
    return c.passed


# --------------------------------------------------------------------- token matching
def test_ordered_subsequence_and_phrase_with_slop() -> None:
    assert ordered_subsequence(["A", "C"], ["A", "B", "C"])
    assert not ordered_subsequence(["C", "A"], ["A", "B", "C"])
    assert ordered_subsequence(["A", "A"], ["A", "B", "A"]) and not ordered_subsequence(
        ["A", "A"], ["A"]
    )
    assert not ordered_subsequence([], ["A"])
    assert not phrase_match(["A", "C"], ["A", "B", "C"], 0)
    assert phrase_match(["A", "C"], ["A", "B", "C"], 1)
    assert phrase_match(["A", "B"], ["A", "B", "C"], 0)
    assert not phrase_match(["B", "A"], ["A", "B", "C"], 5)
    assert phrase_match(["B", "A"], ["A", "B", "C"], 0, ordered=False)
    assert not phrase_match(["A", "A"], ["A", "B"], 3)  # positions must be distinct
    assert phrase_match(["A", "B", "C"], ["A", "X", "B", "Y", "C"], 1)
    assert not phrase_match(["A", "B", "C"], ["A", "X", "B", "Y", "Z", "C"], 1)  # per-gap bound


# ------------------------------------------------------------------------- has_events
def test_without_max_gap_the_episode_level_subsequence_is_checked(ctx: dict[str, Any]) -> None:
    assert passed(ctx, eid(0), "GRASP_ACQUIRED", "GRASP_LOSS")  # across segments
    assert passed(ctx, eid(0), "CONTACT_START", "TANGENTIAL_SLIP", "OBJECT_DROP")
    assert not passed(ctx, eid(0), "OBJECT_DROP", "GRASP_ACQUIRED")
    assert not passed(ctx, eid(5), "GRASP_ACQUIRED", "GRASP_LOSS")  # loss comes first
    assert passed(ctx, eid(5), "GRASP_ACQUIRED", "GRASP_LOSS", ordered=False)
    assert not passed(ctx, eid(6), "GRASP_LOSS")
    assert passed(ctx, eid(3), "GRASP_ACQUIRED", "GRASP_LOSS", ordered=True)
    assert passed(ctx, eid(0), "GRASP_LOSS")  # a single token is a list of one
    assert ctx["check"](eid(0), "has_events", "GRASP_LOSS").passed


def test_with_max_gap_the_segment_level_phrase_is_checked(ctx: dict[str, Any]) -> None:
    # ACQUIRED and LOSS are in different segments of episode 0: no segment holds both
    assert not passed(ctx, eid(0), "GRASP_ACQUIRED", "GRASP_LOSS", max_gap=0)
    assert not passed(ctx, eid(0), "GRASP_ACQUIRED", "GRASP_LOSS", max_gap=10)
    # but LOSS then DROP sit next to each other in one segment
    assert passed(ctx, eid(0), "GRASP_LOSS", "OBJECT_DROP", max_gap=0)
    assert passed(ctx, eid(3), "GRASP_ACQUIRED", "GRASP_LOSS", max_gap=0)
    assert not passed(ctx, eid(3), "GRASP_LOSS", "GRASP_ACQUIRED", max_gap=3)
    assert passed(ctx, eid(3), "GRASP_LOSS", "GRASP_ACQUIRED", max_gap=3, ordered=False)


def test_a_segment_subject_is_checked_on_its_own_tokens_with_max_gap(ctx: dict[str, Any]) -> None:
    rows = list(ctx["segments_of"](eid(0), types="event_phase"))
    assert passed(ctx, rows[2], "GRASP_LOSS", "OBJECT_DROP", max_gap=0)  # its own tokens
    assert not passed(ctx, rows[0], "GRASP_LOSS", "OBJECT_DROP", max_gap=0)
    # without max_gap the episode-level reading applies to the segment's episode
    assert passed(ctx, rows[0], "GRASP_LOSS", "OBJECT_DROP")
    by_id = ctx["check"](rows[2].get("segment_id"), "has_events", ["GRASP_LOSS"], max_gap=0)
    assert by_id.passed and by_id.subject_id == rows[2].get("segment_id")


def test_check_args_follow_the_schema_and_validate(ctx: dict[str, Any]) -> None:
    c = ctx["check"](eid(0), "has_events", ["GRASP_ACQUIRED", "GRASP_LOSS"], max_gap=2)
    assert isinstance(c, Check)
    assert c.args == {"tokens": ["GRASP_ACQUIRED", "GRASP_LOSS"], "ordered": True, "max_gap": 2}
    assert "max_gap" not in ctx["check"](eid(0), "has_events", ["GRASP_LOSS"]).args
    for bad in ([], ["NO_SUCH_EVENT"], [3], 7, ["GRASP_LOSS"] * 13):
        with pytest.raises(SdkError):
            ctx["check"](eid(0), "has_events", bad)
    with pytest.raises(SdkError) as info:
        ctx["check"](eid(0), "has_events", ["GRASP_LOS"])
    assert info.value.code == "UnknownValue" and "GRASP_LOSS" in (info.value.hint or "")
    for gap in (-1, True, "2", 1.5):
        with pytest.raises(SdkError):
            ctx["check"](eid(0), "has_events", ["GRASP_LOSS"], max_gap=gap)
    with pytest.raises(SdkError):
        ctx["check"](eid(0), "has_events", ["GRASP_LOSS"], ordered="yes")


# ---------------------------------------------------------------- outcome and failure mode
def test_outcome_and_failure_mode_predicates(world: World, ctx: dict[str, Any]) -> None:
    for r in world.records[:30]:
        ok = ctx["check"](r.episode_id, "outcome_is", "success")
        bad = ctx["check"](r.episode_id, "outcome_is", "failure")
        assert ok.passed == r.task_success and bad.passed == (not r.task_success)
        mode = ctx["check"](r.episode_id, "failure_mode_is", r.failure_mode.value)
        assert mode.passed and mode.predicate == "failure_mode_is"
        other = ctx["check"](r.episode_id, "failure_mode_is", "divergence")
        assert not other.passed
    assert ctx["check"](eid(0), "outcome_is", "failure").args == {"outcome": "failure"}
    assert ctx["check"](eid(0), "failure_mode_is", "slip").args == {"failure_mode": "slip"}


def test_a_check_on_something_absent_is_false_not_an_error(ctx: dict[str, Any]) -> None:
    for pred, value in (
        ("outcome_is", "success"),
        ("failure_mode_is", "none"),
        ("has_events", ["GRASP_LOSS"]),
    ):
        assert not ctx["check"]("01JD8Z3X6QK4M7N9P2R5T89999", pred, value).passed
        assert not ctx["check"](eid(1000), pred, value).passed  # another run's episode


def test_check_vocabulary_errors(ctx: dict[str, Any]) -> None:
    with pytest.raises(SdkError) as info:
        ctx["check"](eid(0), "outcome_ist", "success")
    assert info.value.code == "UnknownValue" and "outcome_is" in (info.value.hint or "")
    with pytest.raises(SdkError):
        ctx["check"](eid(0), "outcome_is", "won")
    with pytest.raises(SdkError):
        ctx["check"](eid(0), "failure_mode_is", "slippage")
    with pytest.raises(SdkError):
        ctx["check"](eid(0), "outcome_is")
    with pytest.raises(SdkError):
        ctx["check"](42, "outcome_is", "success")
    with pytest.raises(SdkError):
        ctx["check"]("", "outcome_is", "success")
    assert set(CHECK_PREDICATES) == {"outcome_is", "failure_mode_is", "has_events"}


# ----------------------------------------------------------------------- set-level check
def test_set_level_check_returns_a_table(world: World, ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"](task_type="stack")
    t = ctx["check"](eps, "outcome_is", "failure")
    assert isinstance(t, Table) and t.columns == ("subject_id", "predicate", "passed")
    assert [r.get("subject_id") for r in t] == list(eps.ids)
    by_id = {r.episode_id: r for r in world.records}
    assert [r.get("passed") for r in t] == [not by_id[i].task_success for i in eps.ids]
    pairs = ctx["twins"](ctx["episodes"](family="fam-f1"), "surface_friction", "any")
    assert isinstance(pairs, Table)
    twin_ok = ctx["check"](pairs, "outcome_is", "success", column="twin_id")
    assert [r.get("subject_id") for r in twin_ok] == [r.get("twin_id") for r in pairs]
    assert [r.get("passed") for r in twin_ok] == [
        by_id[str(r.get("twin_id"))].task_success for r in pairs
    ]
    with pytest.raises(SdkError):
        ctx["check"](pairs, "outcome_is", "success", column="nothing")
    events = ctx["check"](ctx["episodes"](family="fam-f1"), "has_events", ["TANGENTIAL_SLIP"])
    assert [r.get("passed") for r in events] == [True, False, False]  # episodes 0, 6, 12
    with pytest.raises(SdkError):
        ctx["check"]([eid(0)], "outcome_is", "success")


# ------------------------------------------------------------------------------ evidence
def test_evidence_carries_facts_checks_and_pins(world: World, ctx: dict[str, Any]) -> None:
    checks = [
        ctx["check"](eid(0), "outcome_is", "failure"),
        ctx["check"](eid(6), "outcome_is", "success"),
    ]
    ev = ctx["evidence"](eid(0), "failed at lower friction than a successful twin", checks)
    assert isinstance(ev, Evidence) and not ev.contradicted
    assert ev.subject.episode_id == eid(0) and ev.subject.segment_id is None
    assert ev.facts["episode_id"] == eid(0) and ev.facts["task_success"] is False
    assert ev.pins == world.env.pins and ev.pins.catalog_run_id == RUN_ID
    assert isinstance(ev.pins, EvidencePins)
    assert Evidence.model_validate(ev.model_dump(mode="json")) == ev  # id re-checked on load
    again = ctx["evidence"](eid(0), "failed at lower friction than a successful twin", checks)
    assert again.evidence_id == ev.evidence_id  # deterministic


def test_a_failed_check_makes_the_evidence_contradicted_not_dropped(ctx: dict[str, Any]) -> None:
    ev = ctx["evidence"](eid(0), "it succeeded", [ctx["check"](eid(0), "outcome_is", "success")])
    assert ev.contradicted and len(ev.checks) == 1 and not ev.checks[0].passed
    one = ctx["evidence"](eid(0), "single check", ctx["check"](eid(0), "outcome_is", "failure"))
    assert len(one.checks) == 1
    none = ctx["evidence"](eid(0), "no checks")
    assert none.checks == () and not none.contradicted


def test_evidence_of_a_pair_row_keeps_the_twin_id_and_of_a_segment_row_its_interval(
    ctx: dict[str, Any],
) -> None:
    pairs = ctx["twins"](ctx["episodes"](family="fam-f1"), "surface_friction", "opposite")
    row = next(r for r in pairs if r.get("episode_id") == eid(0))
    ev = ctx["evidence"](row, "pair", [ctx["check"](row.get("twin_id"), "outcome_is", "success")])
    assert ev.subject.episode_id == eid(0) and ev.facts["twin_id"] == eid(6)
    seg = list(ctx["segments_of"](eid(0), types="event_phase"))[1]
    ev2 = ctx["evidence"](seg, "slip segment")
    assert ev2.subject.segment_id == seg.get("segment_id")
    assert (ev2.subject.start_sec, ev2.subject.end_sec) == (3.0, 6.0)


def test_evidence_argument_errors(ctx: dict[str, Any]) -> None:
    eps = ctx["episodes"]()
    with pytest.raises(SdkError):
        ctx["evidence"](eps, "a set is not one subject")
    with pytest.raises(SdkError):
        ctx["evidence"](eid(0), "")
    with pytest.raises(SdkError):
        ctx["evidence"](eid(0), "x" * 2001)
    with pytest.raises(SdkError):
        ctx["evidence"](eid(0), "fake check", ["outcome_is"])
    with pytest.raises(SdkError):
        ctx["evidence"](eid(0), "too many", [ctx["check"](eid(0), "outcome_is", "failure")] * 21)
    with pytest.raises(SdkError):
        ctx["evidence"](eid(0), "bad checks type", 5)
    absent = ctx["evidence"]("01JD8Z3X6QK4M7N9P2R5T89999", "nothing known")
    assert absent.facts == {} and absent.subject.episode_id == "01JD8Z3X6QK4M7N9P2R5T89999"
