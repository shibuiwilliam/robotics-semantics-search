"""Negation, negated comparators and cross-field disjunction (rules, no model).

Safety contract (RV-2): a query may lose its filter (a missing filter is acceptable) but must never
get a filter of the OPPOSITE meaning. The plan schema has no negated filter, so a negated
robot / failure / event / control mode is dropped (with a ``negated_mention`` note), a negated
numeric comparator is flipped (``not over 2 kg`` -> ``<= 2``), and a negation with no complement
(``not between``, ``not exactly``) is dropped (``negated_value``). ``A or B`` across different
fields would be an AND of hard filters, so it is dropped too (``or_dropped``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import pytest

from robosearch.schemas.channels import QueryVectorKey
from robosearch.search.query_router import QueryRouter

MASS: Final = "params.object_mass_kg"
FRICTION: Final = "params.surface_friction"
ROBOT: Final = "params.robot_model"
CTRL: Final = "params.ctrl_mode"
SUCCESS: Final = "params.task_success"
FAILURE: Final = "params.failure_mode"
STABILITY: Final = "params.physics_stability_score"
FORCE: Final = "sensor_stats.peak_contact_force_n"

Bounds = dict[str, object]
Filters = dict[str, Bounds]


def gt(v: float) -> float:
    """The inclusive lower bound that encodes ``> v``."""
    return math.nextafter(v, math.inf)


def lt(v: float) -> float:
    """The inclusive upper bound that encodes ``< v``."""
    return math.nextafter(v, -math.inf)


@dataclass(frozen=True, slots=True)
class Probe:
    query: str
    filters: Filters = field(default_factory=lambda: {})  # exact hard filters by field
    events: tuple[str, ...] | None = None  # expected event_query tokens (None: no event query)
    note: str | None = None  # a diagnostics code that must be present
    no_vectors: tuple[QueryVectorKey, ...] = ()


def _p(query: str, filters: Filters | None = None, **kw: object) -> Probe:
    return Probe(query, filters or {}, **kw)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- comparators (controls)
COMPARATORS: Final = [
    _p("mass at most 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass at least 2 kg", {MASS: {"gte": 2.0}}),
    _p("mass no more than 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass no less than 2 kg", {MASS: {"gte": 2.0}}),
    _p("mass not more than 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass not less than 2 kg", {MASS: {"gte": 2.0}}),
    _p("mass exceeding 2 kg", {MASS: {"gte": gt(2.0)}}),
    _p("mass over 2 kg", {MASS: {"gte": gt(2.0)}}),
    _p("mass under 2 kg", {MASS: {"lte": lt(2.0)}}),
    _p("mass below 2 kg", {MASS: {"lte": lt(2.0)}}),
    _p("mass atleast 2 kg", {MASS: {"gte": 2.0}}),
    _p("mass atmost 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass abouve 2 kg", {MASS: {"gte": gt(2.0)}}),  # typo repaired
    _p("質量2kg以上", {MASS: {"gte": 2.0}}),
    _p("質量2kg以下", {MASS: {"lte": 2.0}}),
    _p("質量2kg未満", {MASS: {"lte": lt(2.0)}}),
    _p("質量2kg超", {MASS: {"gte": gt(2.0)}}),
    _p("質量は2kgを下回らない", {MASS: {"gte": 2.0}}),
    _p("質量が2kgを超えない", {MASS: {"lte": 2.0}}),
    _p("質量が2kgを超える", {MASS: {"gte": gt(2.0)}}),
]

# ----------------------------------------------------------- negated comparators: flipped bounds
NEGATED_COMPARATORS: Final = [
    _p("mass not over 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass is not over 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass not under 2 kg", {MASS: {"gte": 2.0}}),
    _p("mass does not exceed 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass isn't above 2 kg", {MASS: {"lte": 2.0}}),
    _p("mass is not at least 2 kg", {MASS: {"lte": lt(2.0)}}),
    _p("mass is not at most 2 kg", {MASS: {"gte": gt(2.0)}}),
    _p("mass not 2 kg or more", {MASS: {"lte": lt(2.0)}}),
    _p("friction not above 0.5", {FRICTION: {"lte": 0.5}}),
    _p("friction not below 0.3", {FRICTION: {"gte": 0.3}}),
    _p("friction is not less than 0.3", {FRICTION: {"gte": 0.3}}),
    _p("friction no greater than 0.8", {FRICTION: {"lte": 0.8}}),
    _p("friction never exceeding 0.8", {FRICTION: {"lte": 0.8}}),
    _p("friction without exceeding 0.8", {FRICTION: {"lte": 0.8}}),
    _p("frikction not below 0.3", {FRICTION: {"gte": 0.3}}),  # typo repaired
    _p("質量2kg以上ではない", {MASS: {"lte": lt(2.0)}}),
    _p("質量が2kg以下ではない", {MASS: {"gte": gt(2.0)}}),
    _p("質量2kg未満ではない", {MASS: {"gte": 2.0}}),
    _p("摩擦が0.3未満でない", {FRICTION: {"gte": 0.3}}),
    _p("摩擦が0.3以上じゃない", {FRICTION: {"lte": lt(0.3)}}),
]

# ---------------------------------------- negated value with no complement: no filter, a note
NEGATED_VALUES: Final = [
    _p("mass is not between 1 and 3 kg", note="negated_value"),
    _p("mass is not exactly 2 kg", note="negated_value"),
    _p("mass is not about 2 kg", note="negated_value"),
    _p("mass not ovr 2 kg", note="negated_value"),  # unknown comparator word after the negator
    _p("mass is not ovre 2 kg", note="negated_value"),
    _p("no friction below 0.3", note="negated_value"),
    _p("mass: not 2 kg", note="negated_value"),
    _p("no 2 kg", note="negated_value"),
]

# ------------------------------------------------- negated robot / control mode / viewpoint
NEGATED_ENUMS: Final = [
    _p("not franka", note="negated_mention"),
    _p("Franka以外のロボット", note="negated_mention"),
    _p("Franka以外", note="negated_mention"),
    _p("robots other than franka", note="negated_mention"),
    _p("any robot except franka", note="negated_mention"),
    _p("non-franka robots", note="negated_mention"),
    _p("not the franka", note="negated_mention"),
    _p("robots except ur5e", note="negated_mention"),
    _p("robots excluding ur5e and franka", note="negated_mention"),
    _p("UR5eとFrankaを除く", note="negated_mention"),
    _p("not ur5e or franka", note="negated_mention"),
    _p("ur5e not franka", {ROBOT: {"eq": "ur5e_2f85"}}, note="negated_mention"),
    _p("ur5e, not franka", {ROBOT: {"eq": "ur5e_2f85"}}, note="negated_mention"),
    _p("not franka but ur5e", {ROBOT: {"eq": "ur5e_2f85"}}, note="negated_mention"),
    _p("Franka以外でトルク制御", {CTRL: {"eq": "torque"}}, note="negated_mention"),
    _p("not torque control", note="negated_mention"),
    _p("non-torque control", note="negated_mention"),
    _p("トルク制御ではなく位置制御", {CTRL: {"eq": "position"}}, note="negated_mention"),
    _p(
        "not wrist camera",
        note="negated_mention",
        no_vectors=(QueryVectorKey.text_to_video_wrist,),
    ),
]

# ------------------------------------------- negated failure words: never failure_mode / event
NEGATED_FAILURES: Final = [
    _p("slip-free grasp", note="negated_mention"),
    _p("slip free", note="negated_mention"),
    _p("slip: none", note="negated_mention"),
    _p("non-slip grasp", note="negated_mention"),
    _p("drop-free lift", note="negated_mention"),
    _p("drops free grasp", note="negated_mention"),
    _p("collision-free grasp", note="negated_mention"),
    _p("without slip", note="negated_mention"),
    _p("free of slip", note="negated_mention"),
    _p("no slip", note="negated_mention"),
    _p("zero slip", note="negated_mention"),
    _p("didn't slip", note="negated_mention"),
    _p("slip never occurs", note="negated_mention"),
    _p("slip does not occur", note="negated_mention"),
    _p("no slip or drop", note="negated_mention"),
    _p("without any slip or drop", note="negated_mention"),
    _p("no slip, no drop", note="negated_mention"),
    _p("no collisions", note="negated_mention"),
    _p("the object never dropped", note="negated_mention"),
    _p("滑りのない把持", note="negated_mention"),
    _p("滑りなしの把持", note="negated_mention"),
    _p("滑りなし", note="negated_mention"),
    _p("滑りではない", note="negated_mention"),
    _p("滑りがない把持", note="negated_mention"),
    _p("滑りや落下がない", note="negated_mention"),
    _p("滑りも落下もない", note="negated_mention"),
    _p("滑ることなく把持", note="negated_mention"),
    _p("落下なしの把持", note="negated_mention"),
    _p("衝突のない軌道", note="negated_mention"),
    _p("衝突がなかった", note="negated_mention"),
    _p("衝突しない", note="negated_mention"),
    _p("衝突しなかった", note="negated_mention"),
    _p("力覚スパイクはない", note="negated_mention"),
    _p("force spike without slip", events=("FORCE_SPIKE_Z",), note="negated_mention"),
    _p("force spike then no slip", events=("FORCE_SPIKE_Z",), note="negated_mention"),
    _p("力覚スパイク後に滑りなし", events=("FORCE_SPIKE_Z",), note="negated_mention"),
]

# -------------------------------- outcome words: the existing design maps negation to task_success
NEGATED_OUTCOMES: Final = [
    _p("no failure", {SUCCESS: {"eq": True}}),
    _p("not a failure", {SUCCESS: {"eq": True}}),
    _p("without failure", {SUCCESS: {"eq": True}}),
    _p("失敗しなかった", {SUCCESS: {"eq": True}}),
    _p("失敗ではない", {SUCCESS: {"eq": True}}),
    _p("成功しなかった", {SUCCESS: {"eq": False}}),
    _p("成功ではない", {SUCCESS: {"eq": False}}),
    _p("unsuccessful grasp", {SUCCESS: {"eq": False}}),
    _p("success without collision", {SUCCESS: {"eq": True}}, note="negated_mention"),
]

# ------------------------------------------------ A or B across fields: no hard filter for either
CROSS_FIELD_OR: Final = [
    _p("franka or position control", note="or_dropped"),
    _p("franka or torque control", note="or_dropped"),
    _p("フランカまたはトルク制御", note="or_dropped"),
    _p("franka or ur5e or torque control", note="or_dropped"),
    _p("ur5e or heavy", note="or_dropped"),
    _p("heavy or franka", note="or_dropped"),
    _p("heavy or light", note="or_dropped"),
    _p("mass over 2 kg or friction below 0.3", note="or_dropped"),
    _p("質量2kg以上または摩擦0.3以下", note="or_dropped"),
    _p("slip or franka", note="or_dropped"),
    _p("failed or ur5e", note="or_dropped"),
    _p("mass over 2 kg or over 3 kg", note="or_dropped"),
    _p("mass under 1 kg or over 3 kg", note="or_dropped"),
]

# --------------------------------- same-field OR stays an `in`; AND stays a conjunction (controls)
SAME_FIELD_OR_AND: Final = [
    _p("franka or ur5e", {ROBOT: {"in": ("franka_panda", "ur5e_2f85")}}),
    _p("フランカかUR5e", {ROBOT: {"in": ("franka_panda", "ur5e_2f85")}}),
    _p("フランカもしくはUR5e", {ROBOT: {"in": ("franka_panda", "ur5e_2f85")}}),
    _p("torque control or position control", {CTRL: {"in": ("torque", "position")}}),
    _p("position or velocity control", {CTRL: {"in": ("position", "velocity")}}),
    _p("mass 1 kg or 2 kg", {MASS: {"in": (1.0, 2.0)}}),
    _p("friction 0.3 or 0.5", {FRICTION: {"in": (0.3, 0.5)}}),
    _p("質量1kgか2kg", {MASS: {"in": (1.0, 2.0)}}),
    _p("mass 2 kg or 2 kg", {MASS: {"eq": 2.0}}),
    _p(
        "franka or ur5e torque control",
        {ROBOT: {"in": ("franka_panda", "ur5e_2f85")}, CTRL: {"eq": "torque"}},
    ),
    _p("franka and torque control", {ROBOT: {"eq": "franka_panda"}, CTRL: {"eq": "torque"}}),
    _p("heavy and franka", {MASS: {"gte": 0.65}, ROBOT: {"eq": "franka_panda"}}),
    _p(
        "mass over 2 kg and friction below 0.3",
        {MASS: {"gte": gt(2.0)}, FRICTION: {"lte": lt(0.3)}},
    ),
    _p("質量2kg以上かつ摩擦0.3以下", {MASS: {"gte": 2.0}, FRICTION: {"lte": 0.3}}),
]

# ---------------------------------- R1: a negated failure KIND also removes its head noun "failure"
NEGATED_HEAD_NOUN: Final = [
    _p("no slip failures", note="negated_mention"),
    _p("no drop failures", note="negated_mention"),
    _p("without slip failure", note="negated_mention"),
    _p("episodes without collision failure", note="negated_mention"),
    _p("without collision failures", note="negated_mention"),
    _p("not a drop failure", note="negated_mention"),
    _p("non-slip failures", note="negated_mention"),
    _p("no slip or drop failures", note="negated_mention"),
    _p("滑りの失敗がない", note="negated_mention"),
    _p("滑り失敗なし", note="negated_mention"),
    _p("落下失敗はない", note="negated_mention"),
    _p("no drop failure in franka runs", {ROBOT: {"eq": "franka_panda"}}),
    _p("no slip failures but franka", {ROBOT: {"eq": "franka_panda"}}),
    _p("franka no slip failures", {ROBOT: {"eq": "franka_panda"}}),
    # controls: the bare outcome word keeps today's meaning
    _p("no failures", {SUCCESS: {"eq": True}}),
    _p(
        "slip failures",
        {FAILURE: {"eq": "slip"}, SUCCESS: {"eq": False}},
        events=("TANGENTIAL_SLIP",),
    ),
]

# ------------------------------------------------------------ R2: neither X nor Y / XでもYでもない
NEITHER_NOR: Final = [
    _p("neither franka nor ur5e", note="negated_mention"),
    _p("no franka nor ur5e", note="negated_mention"),
    _p("neither franka nor ur5e pick", note="negated_mention"),
    _p("neither slip nor drop", note="negated_mention"),
    _p("neither slip nor franka", note="negated_mention"),
    _p("neither torque nor position control", note="negated_mention"),
    _p("フランカでもUR5eでもない", note="negated_mention"),
    _p("フランカでもUR5eでもなく", note="negated_mention"),
    _p("滑りでも落下でもない", note="negated_mention"),
    _p("neither under 2 nor over 5 kg", {MASS: {"gte": 2.0, "lte": 5.0}}),
]

# --------------------------------------------- R3: negative literals (false, !=, <>, ≠)
NEGATIVE_LITERALS: Final = [
    _p("success false", {SUCCESS: {"eq": False}}),
    _p("task_success false", {SUCCESS: {"eq": False}}),
    _p("success = false", {SUCCESS: {"eq": False}}),
    _p("success: no", {SUCCESS: {"eq": False}}),
    _p("failed: false", {SUCCESS: {"eq": True}}),
    _p("failure: true", {SUCCESS: {"eq": False}}),
    _p("success: true", {SUCCESS: {"eq": True}}),
    _p("success: no longer", {SUCCESS: {"eq": True}}),  # "no longer" is not a negative literal
    _p("success: 0.5", {SUCCESS: {"eq": True}}),
    _p("mass != 2 kg", note="negated_value"),
    _p("mass <> 2 kg", note="negated_value"),
    _p("mass ≠ 2 kg", note="negated_value"),
    _p("mass ≠ 2 kg or more", note="negated_value"),
    _p("mass is not equal to 2 kg", note="negated_value"),
    _p("mass is not 2 kg", note="negated_value"),
    _p("質量が2kgと等しくない", note="negated_value"),
    _p("質量が2kg以外", note="negated_value"),
]

# ---------- R4: chains: unit-less comparator numbers inherit, OR is dropped, AND stays two-sided
COMPARATOR_CHAINS: Final = [
    _p("less than 2 or more than 5 kg", note="or_dropped"),
    _p("under 2 or over 5 kg", note="or_dropped"),
    _p("less than 2 kg or more than 5", note="or_dropped"),
    _p("under 2 kg or over 5 kg", note="or_dropped"),
    _p("friction less than 0.2 or more than 0.8", note="or_dropped"),
    _p("force under 40 or over 80 N", note="or_dropped"),
    _p("質量が2kg未満または5kg超", note="or_dropped"),
    _p("at least 2 but less than 5 kg", {MASS: {"gte": 2.0, "lte": lt(5.0)}}),
    _p("at least 2 but no more than 5 kg", {MASS: {"gte": 2.0, "lte": 5.0}}),
    _p("over 2 and not over 5 kg", {MASS: {"gte": gt(2.0), "lte": 5.0}}),
    _p("over 2 kg yet under 5", {MASS: {"gte": gt(2.0), "lte": lt(5.0)}}),
    _p("mass more than 2 and less than 5 kg", {MASS: {"gte": gt(2.0), "lte": lt(5.0)}}),
    _p("mass over 2 kg and under 5 kg", {MASS: {"gte": gt(2.0), "lte": lt(5.0)}}),
    _p("mass between 2 and 5 kg but not over 4", {MASS: {"gte": 2.0, "lte": 4.0}}),
    _p("質量が2kgより大きく5kg未満", {MASS: {"gte": gt(2.0), "lte": lt(5.0)}}),
    _p("2kg以上5kg以下", {MASS: {"gte": 2.0, "lte": 5.0}}),
    _p("force over 40 N and under 80", {FORCE: {"gte": gt(40.0), "lte": lt(80.0)}}),
    _p("stability over 20 and under 80%", {STABILITY: {"gte": gt(0.2), "lte": lt(0.8)}}),
    _p("安定性が20%超80%未満", {STABILITY: {"gte": gt(0.2), "lte": lt(0.8)}}),
    # one clause of the chain cannot be parsed: the whole chain goes, never half of it
    _p("over 2 kg and less than 3 events", note="chain_unparsed"),
    _p("over 2 kg and under 5 oz", note="chain_unparsed"),
    _p("over 2 kg and under 5 mm", note="chain_unparsed"),
    _p("force over 40 mN and under 80 N", note="chain_unparsed"),
    # controls: independent clauses of different fields are unaffected
    _p("over 2 kg and friction below 0.3", {MASS: {"gte": gt(2.0)}, FRICTION: {"lte": lt(0.3)}}),
    _p("mass over 2 kg and within 3 s", {MASS: {"gte": gt(2.0)}}),
]

# ------------------------------------------------- unsupported unit words and "or equal" tails
UNITS_AND_TAILS: Final = [
    _p("mass over 2 oz", note="unsupported_unit"),
    _p("mass over 2 tons", note="unsupported_unit"),
    _p("force over 40 mN", note="unsupported_unit"),
    _p("below 2 kg or equal", {MASS: {"lte": 2.0}}),
    _p("mass over 2 kg or equal", {MASS: {"gte": 2.0}}),
    _p("mass over 2 kg, or equal to", {MASS: {"gte": 2.0}}),
    _p("above 2 kg inclusive", {MASS: {"gte": 2.0}}),
]

ALL_PROBES: Final = (
    COMPARATORS
    + NEGATED_COMPARATORS
    + NEGATED_VALUES
    + NEGATED_ENUMS
    + NEGATED_FAILURES
    + NEGATED_OUTCOMES
    + CROSS_FIELD_OR
    + SAME_FIELD_OR_AND
    + NEGATED_HEAD_NOUN
    + NEITHER_NOR
    + NEGATIVE_LITERALS
    + COMPARATOR_CHAINS
    + UNITS_AND_TAILS
)


def test_probe_matrix_size() -> None:
    assert len(ALL_PROBES) >= 40
    assert len({p.query for p in ALL_PROBES}) == len(ALL_PROBES)  # no duplicate probe


@pytest.mark.parametrize("probe", ALL_PROBES, ids=lambda p: p.query)
def test_probe(router: QueryRouter, probe: Probe) -> None:
    plan, diag = router.route_with_diagnostics(probe.query)
    got = {f.field: f.model_dump(exclude_none=True, by_alias=True) for f in plan.hard_filters}
    expected = {name: {"field": name, **bounds} for name, bounds in probe.filters.items()}
    assert got == expected, (probe.query, got)
    tokens = None if plan.event_query is None else tuple(t.value for t in plan.event_query.tokens)
    assert tokens == probe.events, (probe.query, tokens)
    if probe.note is not None:
        assert probe.note in diag.codes(), (probe.query, diag.codes())
    keys = {v.key for v in plan.vector_queries}
    assert not keys & set(probe.no_vectors)


@pytest.mark.parametrize("probe", NEGATED_FAILURES, ids=lambda p: p.query)
def test_negated_failure_never_filters_the_positive(router: QueryRouter, probe: Probe) -> None:
    plan = router.route(probe.query)
    assert all(f.field not in (FAILURE, SUCCESS) for f in plan.hard_filters)
    if probe.events is None:
        assert plan.event_query is None
    else:
        assert "TANGENTIAL_SLIP" not in {t.value for t in plan.event_query.tokens}  # type: ignore[union-attr]


# --------------------------------------------------------------- explicit regression cases
def test_reviewer_defects_each_returns_no_opposite_filter(router: QueryRouter) -> None:
    for query in ("not franka", "Franka以外のロボット"):
        assert all(f.field != ROBOT for f in router.route(query).hard_filters), query
    mass = router.route("mass is not over 2 kg").hard_filters
    assert [(f.field, f.gte, f.lte) for f in mass] == [(MASS, None, 2.0)]
    friction = router.route("friction not below 0.3").hard_filters
    assert [(f.field, f.gte, f.lte) for f in friction] == [(FRICTION, 0.3, None)]
    for query in ("slip-free grasp", "滑りのない把持", "without slip", "zero slip", "滑りなし"):
        plan = router.route(query)
        assert plan.event_query is None and not plan.hard_filters, query


def test_negation_notes_never_leak_the_negator_into_the_lexical_query(router: QueryRouter) -> None:
    assert router.route("slip-free grasp").lexical_query == "grasp"
    assert router.route("Franka以外のロボット").lexical_query == "ロボット"
    assert router.route("robots other than franka").lexical_query == "robots"


def test_cross_field_or_keeps_the_words_in_the_lexical_query(router: QueryRouter) -> None:
    plan = router.route("franka or position control pick")
    assert not plan.hard_filters
    assert plan.lexical_query is not None
    assert {"franka", "pick"} <= set(plan.lexical_query.split())


def test_or_inside_a_numeric_range_is_not_a_cross_field_or(router: QueryRouter) -> None:
    plan = router.route("mass between 1 and 3 kg or franka")
    assert [f.field for f in plan.hard_filters] == []
    assert router.route("mass between 1 and 3 kg").hard_filters[0].gte == 1.0


def test_negation_does_not_reach_across_a_clause(router: QueryRouter) -> None:
    """A negator belongs to the next mention only; a later robot keeps its filter."""
    plan = router.route("no slip, franka torque control")
    assert {f.field for f in plan.hard_filters} == {ROBOT, CTRL}
    assert plan.event_query is None


def test_partial_negation_keeps_the_other_constraints(router: QueryRouter) -> None:
    plan = router.route("franka without slip, mass at least 2 kg")
    assert {f.field: f.model_dump(exclude_none=True, by_alias=True) for f in plan.hard_filters} == {
        ROBOT: {"field": ROBOT, "eq": "franka_panda"},
        MASS: {"field": MASS, "gte": 2.0},
    }
    assert plan.event_query is None
