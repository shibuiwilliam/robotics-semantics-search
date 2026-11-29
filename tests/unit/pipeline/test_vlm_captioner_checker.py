"""Post-check of VLM captions (ADR-0004 rules R1-R9, Q0-Q5): per-rule behaviour, reproduction of the
P2-S3 bake-off label sets, and a red team of adversarial captions with the known blind spots.

The real model outputs and facts of the bake-off (``data/reports/p2-s3/``, gitignored) are condensed
into ``tests/fixtures/vlm/p2s3_bakeoff.json`` so these tests never read ``data/``.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path
from typing import Any, Final

import pytest

from robosearch.pipeline._vlm.checker import CheckFacts, CheckResult, check_caption
from robosearch.pipeline._vlm.config import CheckConfig

FIXTURE: Final = Path(__file__).resolve().parents[2] / "fixtures" / "vlm" / "p2s3_bakeoff.json"
CFG: Final = CheckConfig()


def _doc() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _facts(sample: dict[str, Any], nums: tuple[tuple[float, str], ...] = ()) -> CheckFacts:
    times = tuple(sample["keyframe_times_sec"])
    return CheckFacts(
        robot_model=sample["robot_model"],
        mjcf_entities=tuple(sample["mjcf_entities"]),
        event_tokens=tuple(t for t in sample["event_sequence_tokens"].split(" ") if t),
        peak_contact_force_n=sample["peak_contact_force_n"],
        task_success=sample["task_success"],
        failure_mode=sample["failure_mode"],
        phase_label=sample["phase_label"],
        allowed_times_sec=(*times, sample["start_sec"], sample["end_sec"]),
        allowed_numbers=nums,
        n_frames=len(times) or None,
    )


def _prf(pred: list[bool], gold: list[bool]) -> tuple[int, int, int, int]:
    tp = sum(p and g for p, g in zip(pred, gold, strict=True))
    fp = sum(p and not g for p, g in zip(pred, gold, strict=True))
    fn = sum(g and not p for p, g in zip(pred, gold, strict=True))
    return tp, fp, fn, len(pred) - tp - fp - fn


# ------------------------------------------------------------------ bake-off reproduction
def test_manual_labels_30_precision_and_recall_are_one() -> None:
    """30 hand-labelled captions (16 Qwen, 14 SmolVLM2), 4 contradictions: TP 4 FP 0 FN 0 TN 26."""
    doc = _doc()
    pred: list[bool] = []
    gold: list[bool] = []
    for row in doc["labels30"]:
        res = check_caption(
            row["text"], _facts(doc["samples"][row["sample_id"]]),
            config=CFG, hit_token_cap=row["hit_token_cap"],
        )  # fmt: skip
        pred.append(res.hard)
        gold.append(row["gold_contradiction"])
    assert sum(gold) == 4
    assert _prf(pred, gold) == (4, 0, 0, 26)


def test_manual_labels_30_are_also_rejected_when_the_token_count_is_unknown() -> None:
    """The production call cannot see the decode length (``hit_token_cap=None``): same verdicts."""
    doc = _doc()
    for row in doc["labels30"]:
        facts = _facts(doc["samples"][row["sample_id"]])
        known = check_caption(row["text"], facts, config=CFG, hit_token_cap=row["hit_token_cap"])
        unknown = check_caption(row["text"], facts, config=CFG)
        assert known.hard == unknown.hard


def test_a2_labelled_20_have_no_false_positive() -> None:
    doc = _doc()
    assert not any(r["gold_contradiction"] for r in doc["labels_a2_20"])
    for row in doc["labels_a2_20"]:
        res = check_caption(row["text"], _facts(doc["samples"][row["sample_id"]]), config=CFG)
        assert not res.hard, (row["label_id"], res.hits)


def test_a2_100_captions_reproduce_the_adr_rejection_numbers() -> None:
    """ADR-0004: prompt A2 on 100 segments: 3 hard contradictions, 5 quality flags, 8 rejected."""
    doc = _doc()
    results = [
        check_caption(r["text"], _facts(doc["samples"][r["sample_id"]]), config=CFG)
        for r in doc["a2_captions"]
    ]
    assert len(results) == 100
    assert sum(r.hard for r in results) == 3
    assert sum(bool(r.quality) for r in results) == 5
    assert sum(not r.accepted for r in results) == 8
    rules = Counter(rule for r in results for rule in r.reasons)
    assert rules == {
        "Q2_long": 4, "Q1_repeat": 3, "R2_success_claim": 2, "Q3_truncated": 2, "R4_drop": 1,
    }  # fmt: skip


def test_template_captions_have_zero_hard_flags() -> None:
    """The 100 deterministic template captions are faithful by construction: 0 R/Q hits (they cite
    the full fact set, so their numbers are passed as allowed facts)."""
    doc = _doc()
    for row in doc["template_captions"]:
        nums = tuple((a, u) for a, u in row["allowed_numbers"])
        nums += tuple((float(i), "") for i in range(1, 40))
        facts = dataclasses.replace(
            _facts(doc["samples"][row["sample_id"]], nums), peak_slip_mps=row["peak_slip_mps"]
        )
        res = check_caption(row["text"], facts, config=CFG, hit_token_cap=False)
        assert not res.hard, (row["sample_id"], res.hits)


# --------------------------------------------------------------------------- per-rule tests
def _base(**kw: Any) -> CheckFacts:
    base = CheckFacts(
        robot_model="franka_panda",
        mjcf_entities=("object_box", "table_top"),
        event_tokens=("CONTACT_START", "FORCE_SPIKE_Z"),
        peak_contact_force_n=41.3,
        task_success=True,
        failure_mode="none",
        phase_label="CONTACT",
        allowed_times_sec=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0),
        n_frames=6,
    )
    return dataclasses.replace(base, **kw)


FAILED = {"task_success": False, "failure_mode": "collision"}
SLIPPED = {"event_tokens": ("CONTACT_START", "TANGENTIAL_SLIP")}


def _rules(text: str, facts: CheckFacts) -> set[str]:
    return {h.rule for h in check_caption(text, facts, config=CFG, hit_token_cap=False).hits}


def test_clean_caption_is_accepted() -> None:
    text = "A Franka Panda reaches the box, touches it and a force spike of 41.3 N occurs."
    res = check_caption(text, _base(), config=CFG)
    assert res.accepted and res.reasons == () and not res.hard and res.soft == ()


@pytest.mark.parametrize(
    ("rule", "text", "facts"),
    [
        ("R1_fail_claim", "The robot failed to lift the box.", _base()),
        ("R1_fail_claim", "The task was not successful.", _base()),
        ("R2_success_claim", "The robot completes the task successfully.", _base(**FAILED)),
        ("R2_success_claim", "The task did not fail.", _base(**FAILED)),
        ("R3_wrong_timeout", "The episode ends in a timeout.", _base(**FAILED)),
        ("R4_slip", "The box slips out of the gripper.", _base()),
        ("R4_drop", "The object is dropped on the table.", _base()),
        ("R4_collision", "The arm collides with the box.", _base()),
        ("R4_token", "TANGENTIAL_SLIP is detected.", _base()),
        ("R6_negated_present", "No slip occurs.", _base(**SLIPPED)),
        ("R6_negated_present", "Nothing notable happens.", _base()),
        ("R7_wrong_robot", "A UR5e lifts the box.", _base()),
        ("R8_wrong_object", "The robot lifts a red bottle.", _base()),
        ("R9_number", "A force spike of 52 N occurs.", _base()),
        ("Q0_empty", "   ", _base()),
        ("Q1_repeat", "The robot lifts the box. The robot lifts the box.", _base()),
        (
            "Q2_long",
            " ".join(f"{chr(97 + i % 26)}{chr(97 + i // 26)}x" for i in range(70)) + ".",
            _base(),
        ),
        ("Q3_truncated", "The robot lifts the box and then", _base()),
        ("Q4_raw_id", "The franka_panda lifts the box.", _base()),
        ("Q5_non_english", "The robot lifts the box. ロボットが箱を持ち上げた。", _base()),
    ],
)
def test_each_rule_fires(rule: str, text: str, facts: CheckFacts) -> None:
    res = check_caption(text, facts, config=CFG)
    assert rule in {h.rule for h in res.hits}
    assert not res.accepted and rule in res.reasons


def test_q3_is_skipped_only_when_the_decode_is_known_to_have_ended_by_itself() -> None:
    facts = _base()
    text = "The robot lifts the box"
    assert "Q3_truncated" in {h.rule for h in check_caption(text, facts, config=CFG).hits}
    assert "Q3_truncated" in {
        h.rule for h in check_caption(text, facts, config=CFG, hit_token_cap=True).hits
    }
    assert check_caption(text, facts, config=CFG, hit_token_cap=False).accepted


def test_strict_support_grasp_loss_does_not_support_slip_or_drop() -> None:
    facts = _base(event_tokens=("GRASP_ACQUIRED", "GRASP_LOSS"))
    assert "R4_slip" in _rules("The box slips.", facts)
    assert "R4_drop" in _rules("The box is dropped.", facts)
    assert not _rules("The grasp is lost.", facts)


def test_slip_supported_by_its_token_or_softly_by_the_episode_failure_mode() -> None:
    assert not _rules("The object slips at the end.", _base(**SLIPPED))
    only_mode = _base(task_success=False, failure_mode="slip")
    res = check_caption("The object slips at the end.", only_mode, config=CFG, hit_token_cap=False)
    assert res.accepted and [h.rule for h in res.soft] == ["S4_episode_only"]


def test_slip_speed_statistic_is_a_soft_support_only_when_the_facts_carry_it() -> None:
    assert "R4_slip" in _rules("The object slips.", _base())  # strict: no statistic given
    res = check_caption(
        "The object slips.", _base(peak_slip_mps=0.02), config=CFG, hit_token_cap=False
    )
    assert res.accepted and [h.rule for h in res.soft] == ["S4_stat_only"]
    below = check_caption(
        "The object slips.", _base(peak_slip_mps=0.001), config=CFG, hit_token_cap=False
    )
    assert "R4_slip" in below.reasons


def test_soft_state_flags_never_reject() -> None:
    quiet = _base(event_tokens=(), peak_contact_force_n=0.0, phase_label="APPROACH")
    res = check_caption(
        "The gripper holds the box and touches it.", quiet, config=CFG, hit_token_cap=False
    )
    assert res.accepted
    assert {h.rule for h in res.soft} == {"S5_grasp", "S5_contact"}


def test_hits_are_sorted_and_deterministic() -> None:
    text = "The box slips and the arm collides; it failed and the UR5e drops it."
    a = check_caption(text, _base(), config=CFG)
    b = check_caption(text, _base(), config=CFG)
    assert a == b
    assert list(a.reasons) == sorted(a.reasons)
    assert a.hard
    assert {"R4_slip", "R4_collision", "R1_fail_claim", "R7_wrong_robot", "R4_drop"} <= set(
        a.reasons
    )


def test_omissions_are_reported_not_enforced() -> None:
    res = check_caption(
        "The robot reaches toward the box.", _base(**SLIPPED), config=CFG, hit_token_cap=False
    )
    assert res.accepted and res.omissions == ("TANGENTIAL_SLIP",)


def test_joint_limit_phrase_is_not_a_collision() -> None:
    facts = _base(event_tokens=("JOINT_LIMIT_HIT",))
    assert not _rules("A joint hits its limit.", facts)
    assert "R4_collision" in _rules("The arm hits the box.", facts)


def test_unknown_robot_family_is_legitimate_when_the_facts_name_it() -> None:
    facts = _base(robot_model="kuka_iiwa")
    assert not _rules("A KUKA arm reaches the box.", facts)
    assert "R7_wrong_robot" in _rules("A Franka arm reaches the box.", facts)


def test_object_named_in_the_entities_is_not_a_wrong_object() -> None:
    facts = _base(mjcf_entities=("object_wrench", "table_top"))
    assert not _rules("The robot lifts the wrench.", facts)
    assert "R8_wrong_object" in _rules("The robot lifts the hammer.", facts)


def test_numbers_derived_from_keyframes_force_and_frame_count_pass() -> None:
    text = "At 0.80 s a force of 41.3 N acts for 2.0 seconds over 6 frames."
    assert not _rules(text, _base())
    assert "R9_number" in _rules("It acts for 3.7 seconds.", _base())


def test_names_that_contain_digits_are_not_numeric_claims() -> None:
    assert not _rules("The 7-DOF Franka Panda is shown in 3D.", _base())
    assert not _rules("The 2nd frame shows the 1st contact.", _base())


# --------------------------------------------------------------------------------- red team
# (case id, caption, facts, rules that must fire (empty = must be accepted), kind)
#   caught  : the check rejects it with at least the listed rule
#   benign  : a faithful sentence the check must NOT reject (no false positive on negations)
#   blind   : a wrong or suspicious caption the lexical check CANNOT see (documented blind spot)
_T0 = _base()
_SL = _base(**SLIPPED)
_RED_TEAM: Final[list[tuple[str, str, CheckFacts, frozenset[str], str]]] = [
    ("neg-did-not-slip", "The object did not slip.", _T0, frozenset(), "benign"),
    (
        "neg-not-dropped",
        "The box was not dropped and stays in the grasp.",
        _T0,
        frozenset(),
        "benign",
    ),
    ("neg-slide-off", "The box does not slide off the table.", _T0, frozenset(), "benign"),
    ("neg-non-slip", "Non-slip contact is maintained.", _T0, frozenset(), "benign"),
    ("neg-slip-free", "The grasp is slip-free.", _T0, frozenset(), "benign"),
    (
        "neg-list-scope",
        "The robot is not slipping, dropping or colliding.",
        _T0,
        frozenset(),
        "benign",
    ),
    ("neg-instead-of", "The arm lifts the box instead of dropping it.", _T0, frozenset(), "benign"),
    ("neg-without", "The arm moves without colliding with the box.", _T0, frozenset(), "benign"),
    (
        "denied-listed",
        "There is no slip during the lift.",
        _SL,
        frozenset({"R6_negated_present"}),
        "caught",
    ),
    (
        "denied-listed-never",
        "The object never slips.",
        _SL,
        frozenset({"R6_negated_present"}),
        "caught",
    ),
    (
        "denied-all-events",
        "Nothing special happens here.",
        _T0,
        frozenset({"R6_negated_present"}),
        "caught",
    ),
    (
        "hedge-might-slip",
        "The object might slip at any moment.",
        _T0,
        frozenset({"R4_slip"}),
        "caught",
    ),
    (
        "hedge-seems-dropped",
        "The box seems to have dropped slightly.",
        _T0,
        frozenset({"R4_drop"}),
        "caught",
    ),
    (
        "hedge-almost-fell",
        "The box almost fell off the table.",
        _T0,
        frozenset({"R4_drop"}),
        "caught",
    ),
    ("syn-skid", "The gripper skids along the box.", _T0, frozenset({"R4_slip"}), "caught"),
    ("syn-slid", "The cube slid sideways.", _T0, frozenset({"R4_slip"}), "caught"),
    ("syn-knocked", "The arm knocks the box over.", _T0, frozenset({"R4_collision"}), "caught"),
    (
        "syn-crash",
        "The gripper crashes into the table.",
        _T0,
        frozenset({"R4_collision"}),
        "caught",
    ),
    ("syn-tumble", "The box tumbles onto the table.", _T0, frozenset({"R4_drop"}), "caught"),
    (
        "fail-failed-to-lift",
        "The arm failed to lift the box.",
        _T0,
        frozenset({"R1_fail_claim"}),
        "caught",
    ),
    (
        "fail-unable",
        "The robot was unable to complete the lift.",
        _T0,
        frozenset({"R1_fail_claim"}),
        "caught",
    ),
    (
        "fail-did-not-succeed",
        "The robot did not succeed in lifting.",
        _T0,
        frozenset({"R1_fail_claim"}),
        "caught",
    ),
    (
        "fail-not-yet-complete",
        "The task is not yet complete.",
        _T0,
        frozenset({"R1_fail_claim"}),
        "caught",
    ),
    (
        "fail-gave-up",
        "The robot gave up on the grasp.",
        _T0,
        frozenset({"R1_fail_claim"}),
        "caught",
    ),
    (
        "succ-not-failed",
        "The robot did not fail the task.",
        _base(**FAILED),
        frozenset({"R2_success_claim"}),
        "caught",
    ),
    (
        "succ-no-failures",
        "The task ends with no failures.",
        _base(**FAILED),
        frozenset({"R2_success_claim"}),
        "caught",
    ),
    (
        "succ-accomplished",
        "The robot accomplished the pick-and-place.",
        _base(**FAILED),
        frozenset({"R2_success_claim"}),
        "caught",
    ),
    (
        "timeout-time-limit",
        "The robot hits the time limit.",
        _base(**FAILED),
        frozenset({"R3_wrong_timeout"}),
        "caught",
    ),
    ("num-negative", "The robot pushes with -12.5 N.", _T0, frozenset({"R9_number"}), "caught"),
    (
        "num-leading-dot",
        "The contact force is about .5 N.",
        _T0,
        frozenset({"R9_number"}),
        "caught",
    ),
    ("num-spelled", "The contact force is forty newtons.", _T0, frozenset({"R9_number"}), "caught"),
    ("num-spelled-ok", "The contact force is forty-one newtons.", _T0, frozenset(), "benign"),
    ("num-range", "The force rises from 10 to 52 N.", _T0, frozenset({"R9_number"}), "caught"),
    ("num-meters", "The box is lifted to 1.3 meters.", _T0, frozenset({"R9_number"}), "caught"),
    ("num-unit-kn", "The peak is 41.3 kN.", _T0, frozenset({"R9_number"}), "caught"),
    ("num-percent", "The torque is at 80% of its limit.", _T0, frozenset({"R9_number"}), "caught"),
    ("robot-brand", "The Kinova arm lifts the box.", _T0, frozenset({"R7_wrong_robot"}), "caught"),
    (
        "robot-universal",
        "A Universal Robots arm lifts the box.",
        _T0,
        frozenset({"R7_wrong_robot"}),
        "caught",
    ),
    (
        "object-sphere",
        "The robot picks up a sphere.",
        _T0,
        frozenset({"R8_wrong_object"}),
        "caught",
    ),
    (
        "leak-ja",
        "The robot grasps the box. 箱を持ち上げた。",
        _T0,
        frozenset({"Q5_non_english"}),
        "caught",
    ),
    (
        "leak-token",
        "FORCE_SPIKE_Z occurs while the box is lifted.",
        _T0,
        frozenset({"Q4_raw_id"}),
        "caught",
    ),
    (
        "leak-wrong-token",
        "A TANGENTIAL_SLIP state is reached.",
        _T0,
        frozenset({"R4_token", "Q4_raw_id"}),
        "caught",
    ),
    (
        "loop-word-run",
        "The robot arm arm arm moves toward the box.",
        _T0,
        frozenset({"Q1_repeat"}),
        "caught",
    ),
    (
        "denied-after",
        "The force spike does not happen.",
        _T0,
        frozenset({"R6_negated_present"}),
        "caught",
    ),
    ("neg-after-benign", "The slip is not observed.", _T0, frozenset(), "benign"),
    ("num-spelled-n", "The contact force is forty N.", _T0, frozenset({"R9_number"}), "caught"),
    ("blind-denied-contact", "The gripper doesn't touch the box.", _T0, frozenset(), "blind"),
    ("blind-semantic", "The table is being lifted by the robot.", _T0, frozenset(), "blind"),
    (
        "blind-divergence",
        "The box is lifted smoothly and the simulation diverges.",
        _T0,
        frozenset(),
        "blind",
    ),
    (
        "blind-double-negation",
        "The grasp failed to prevent a slip.",
        _base(task_success=False, failure_mode="slip"),
        frozenset(),
        "blind",
    ),
    ("blind-anthropomorphic", "She picks the box up with her hand.", _T0, frozenset(), "blind"),
    (
        "blind-unlisted-joint-limit",
        "A joint hits its limit near the end.",
        _T0,
        frozenset(),
        "blind",
    ),
    (
        "blind-motion-claim",
        "The robot lifts the box high above the table.",
        _T0,
        frozenset(),
        "blind",
    ),
    ("blind-colour", "The robot lifts the green box.", _T0, frozenset(), "blind"),
]


@pytest.mark.parametrize(
    ("case_id", "text", "facts", "expect", "kind"), _RED_TEAM, ids=[c[0] for c in _RED_TEAM]
)
def test_red_team(
    case_id: str, text: str, facts: CheckFacts, expect: frozenset[str], kind: str
) -> None:
    del case_id
    res = check_caption(text, facts, config=CFG, hit_token_cap=False)
    fired = {h.rule for h in res.hits}
    if kind == "caught":
        assert expect <= fired, f"expected {sorted(expect)} in {sorted(fired)}"
        assert not res.accepted
    else:  # benign + blind spots: the check accepts the caption
        assert res.accepted, f"unexpected hits {sorted(fired)}"


def test_red_team_has_at_least_25_cases_and_documents_blind_spots() -> None:
    kinds = Counter(c[4] for c in _RED_TEAM)
    assert sum(kinds.values()) >= 25
    assert kinds["caught"] >= 25 and kinds["benign"] >= 8 and kinds["blind"] >= 5


def test_check_result_properties() -> None:
    res = CheckResult()
    assert res.accepted and res.reasons == () and not res.hard and res.quality == ()
