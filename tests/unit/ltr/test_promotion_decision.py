"""Every boundary of P, A and N1 to N5, the served verdict and the pointer action (D-8, D-13)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from robosearch.ltr._eval.verdict import DeltaStat, ProfileEvidence
from robosearch.ltr._promotion.config import load_promotion_config
from robosearch.ltr._promotion.decision import (
    Condition,
    Decision,
    IncumbentDeltas,
    ModelResult,
    candidate_decision,
    demotion_pointer,
    experiment_of,
    negative_control_result,
    pointer_action,
    previous_of,
    promotion_pointer,
    table_verdict,
)
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    ModelBlock,
    RestoredModel,
    build_pointer,
)
from robosearch.schemas import RankingProfile, experiment_id_of

pytestmark = pytest.mark.unit

CFG = load_promotion_config()
ANOMALY = RankingProfile.sensor_anomaly_debug
MINING = RankingProfile.training_data_mining
EPS = 1e-9


def stat(mean: float = 0.1, lo: float = 0.05, hi: float = 0.15) -> DeltaStat:
    return DeltaStat(mean, lo, hi, 60, 30)


def evidence(**over: Any) -> ProfileEvidence:
    fields: dict[str, Any] = {
        "profile": ANOMALY.value,
        "model_run": True,
        "n_tier1_test": 100,
        "n_tier1_defined_ndcg": 50,
        "n_tier1_empty_pool": 15,
        "tier1_ndcg": stat(),
        "tier1_mrr": stat(),
        "tier2_ndcg": stat(0.0, -0.1, 0.0),
        "tier2_mrr": stat(0.0, -0.1, 0.0),
        "masked_ndcg": stat(),
        "masked_mrr": stat(),
        "mask_empty": False,
        "masked_run": True,
        "coverage": {"rrf": 0.95, "model": 0.95, "masked": 0.95},
    }
    fields.update(over)
    return ProfileEvidence(**fields)


def result(**over: Any) -> ModelResult:
    n_tier2 = over.pop("n_tier2", 30)
    targets = over.pop("targets", {})
    corrupted = over.pop("corrupted", (0, 0))
    return ModelResult("a" * 64, evidence(**over), n_tier2, targets, corrupted)


# ------------------------------------------------------------------ served verdict / A
def test_exactly_at_every_threshold_the_table_gives_pass() -> None:
    verdict, _ = table_verdict(result(), CFG)
    assert verdict == "PASS"  # 50 queries, 30 Tier 2, share 0.15, coverage 0.95, T2 upper 0.0


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"n_tier1_defined_ndcg": 49}, "Tier 1 queries"),
        ({"n_tier2": 29}, "Tier 2 queries"),
        ({"n_tier1_empty_pool": 16}, "empty-pool"),
        ({"coverage": {"rrf": 0.949, "model": 1.0, "masked": 1.0}}, "of rrf"),
        ({"coverage": {"rrf": 1.0, "model": 0.949, "masked": 1.0}}, "of model"),
        ({"coverage": {"rrf": 1.0, "model": 1.0, "masked": 0.949}}, "of masked"),
        ({"coverage": {"rrf": 1.0, "model": 1.0}}, "of masked"),
        ({"masked_run": False}, "masked twin"),
        ({"masked_mrr": None}, "masked twin"),
        ({"tier2_mrr": None}, "undefined"),
        ({"model_run": False}, "model not run"),
    ],
)
def test_not_evaluable_wins_over_a_failing_metric(over: dict[str, Any], needle: str) -> None:
    failing = {"tier1_ndcg": stat(-0.5, -0.6, -0.4), **over}
    verdict, reasons = table_verdict(result(**failing), CFG)
    assert verdict == "not_evaluable", reasons
    assert any(needle in r for r in reasons), reasons


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        ({"tier1_ndcg": stat(0.1, 0.0, 0.2)}, "FAIL"),  # CI lower bound must be > 0
        ({"tier1_mrr": stat(0.1, -0.001, 0.2)}, "FAIL"),
        ({"tier2_ndcg": stat(-0.1, -0.2, -EPS)}, "FAIL"),  # significantly worse than RRF
        ({"tier2_mrr": stat(-0.1, -0.2, -EPS)}, "FAIL"),
        ({"masked_mrr": stat(0.0, -0.1, 0.1)}, "CONDITIONAL"),
        ({"masked_ndcg": stat(-0.1, -0.2, 0.1)}, "CONDITIONAL"),
        ({"mask_empty": True, "masked_run": False, "masked_ndcg": None}, "PASS"),
    ],
)
def test_the_rev1_table(over: dict[str, Any], expected: str) -> None:
    assert table_verdict(result(**over), CFG)[0] == expected


# --------------------------------------------------------------------- candidate rule
GOOD = IncumbentDeltas(
    t1_ndcg=stat(EPS, EPS, 0.1),
    t1_mrr=stat(-0.01, -0.1, 0.0),
    t2_ndcg=stat(-0.02, -0.1, 0.0),
    t2_mrr=stat(-0.02, -0.1, 0.0),
)


def decide(
    candidate: ModelResult | None = None,
    *,
    a: str = "PASS",
    incumbent: ModelResult | None = None,
    deltas: IncumbentDeltas | None = GOOD,
    with_incumbent: bool = True,
    profile: RankingProfile = ANOMALY,
) -> tuple[str, set[str]]:
    d = candidate_decision(
        profile,
        candidate=candidate or result(),
        a_verdict=a,  # type: ignore[arg-type]
        incumbent=(incumbent or result()) if with_incumbent else None,
        deltas=deltas if with_incumbent else None,
        config=CFG,
    )
    return d.decision, {c.id for c in d.conditions if not c.passed}


def test_exactly_at_the_n1_to_n3_bounds_promotes() -> None:
    assert decide() == ("promote", set())


@pytest.mark.parametrize(
    ("over", "failed"),
    [
        ({"t1_ndcg": stat(0.0, EPS, 0.1)}, "N1"),  # mean must be > 0
        ({"t1_ndcg": stat(0.05, 0.0, 0.1)}, "N1"),  # CI lower bound must be > 0
        ({"t1_mrr": stat(-0.01 - EPS, -0.1, 0.1)}, "N2"),
        ({"t1_mrr": stat(0.0, -0.1, -EPS)}, "N2"),
        ({"t2_ndcg": stat(-0.02 - EPS, -0.1, 0.1)}, "N3.ndcg@10"),
        ({"t2_ndcg": stat(0.0, -0.1, -EPS)}, "N3.ndcg@10"),
        ({"t2_mrr": stat(-0.02 - EPS, -0.1, 0.1)}, "N3.mrr"),
        ({"t2_mrr": stat(0.0, -0.1, -EPS)}, "N3.mrr"),
    ],
)
def test_one_step_beyond_each_bound_refuses(over: dict[str, Any], failed: str) -> None:
    assert decide(deltas=replace(GOOD, **over)) == ("refuse", {failed})


@pytest.mark.parametrize("verdict", ["FAIL", "CONDITIONAL"])
def test_condition_a_needs_pass_and_conditional_is_refused(verdict: str) -> None:
    assert decide(a=verdict) == ("refuse", {"A"})
    assert decide(a=verdict, with_incumbent=False) == ("refuse", {"A"})


def test_against_an_rrf_incumbent_only_p_a_and_n5_apply() -> None:
    d = candidate_decision(
        ANOMALY, candidate=result(), a_verdict="PASS", incumbent=None, deltas=None, config=CFG
    )
    assert d.decision == "promote"
    assert not any(c.id.startswith("N") for c in d.conditions)


def test_n4_every_target_the_incumbent_meets_must_be_met() -> None:
    incumbent = result(targets={"mrr": "met", "recall_episode@50": "unattainable_on_corpus"})
    assert decide(result(targets={"mrr": "met"}), incumbent=incumbent) == ("promote", set())
    for status in ("not_met", "not_evaluable", "unattainable_on_corpus"):
        assert decide(result(targets={"mrr": status}), incumbent=incumbent) == ("refuse", {"N4"})
    assert decide(result(targets={}), incumbent=incumbent) == ("refuse", {"N4"})
    # a target the incumbent does not meet is not required
    assert decide(result(targets={}), incumbent=result(targets={"mrr": "not_met"}))[0] == "promote"


@pytest.mark.parametrize("corrupted", [(1, 0), (0, 1), (None, 0), (0, None)])
@pytest.mark.parametrize("with_incumbent", [True, False])
def test_n5_mining_shows_no_corrupted_segment(
    corrupted: tuple[int | None, int | None], with_incumbent: bool
) -> None:
    got = decide(result(corrupted=corrupted), profile=MINING, with_incumbent=with_incumbent)
    assert got == ("refuse", {"N5"})
    # no N5 outside training_data_mining
    assert decide(result(corrupted=corrupted), with_incumbent=with_incumbent)[0] == "promote"


@pytest.mark.parametrize(
    ("over", "failed"),
    [
        ({"n_tier1_defined_ndcg": 49}, "P.tier1_queries"),
        ({"n_tier2": 29}, "P.tier2_queries"),
        ({"n_tier1_empty_pool": 16}, "P.empty_pool"),
        ({"coverage": {"rrf": 0.9, "model": 1.0, "masked": 1.0}}, "P.coverage.rrf"),
        ({"coverage": {"rrf": 1.0, "model": 0.9, "masked": 1.0}}, "P.coverage.candidate"),
        ({"coverage": {"rrf": 1.0, "model": 1.0, "masked": 0.9}}, "P.coverage.candidate_masked"),
        ({"masked_run": False}, "P.defined"),
        ({"tier2_ndcg": None}, "P.defined"),
    ],
)
def test_p_failures_are_not_evaluable_never_refuse(over: dict[str, Any], failed: str) -> None:
    decision, ids = decide(result(**over), a="FAIL")
    assert decision == "not_evaluable" and failed in ids


def test_p_covers_the_incumbent_and_undefined_incumbent_deltas() -> None:
    low = result(coverage={"rrf": 1.0, "model": 0.9, "masked": 1.0})
    decision, ids = decide(incumbent=low)
    assert decision == "not_evaluable" and ids == {"P.coverage.incumbent"}
    decision, ids = decide(deltas=replace(GOOD, t2_mrr=None))
    assert decision == "not_evaluable" and "P.defined" in ids
    decision, ids = decide(deltas=None)
    assert decision == "not_evaluable"


# ----------------------------------------------------------------------- pointer action
@pytest.mark.parametrize(
    ("candidate", "served", "expected"),
    [
        ("promote", {}, "promotion"),
        ("promote", {"served": "FAIL"}, "promotion"),
        ("refuse", {"served": "FAIL"}, "demotion"),
        ("refuse", {"served": "CONDITIONAL"}, "demotion"),
        ("not_evaluable", {"served": "PASS", "control": "FAIL"}, "demotion"),
        ("refuse", {"served": "PASS"}, "none"),
        ("refuse", {"served": "not_evaluable"}, "none"),
        ("not_evaluable", {}, "none"),
        ("refuse", {}, "none"),
    ],
)
def test_pointer_action(candidate: str, served: dict[str, str], expected: str) -> None:
    assert pointer_action(candidate, served) == expected  # type: ignore[arg-type]


def _block(letter: str) -> ModelBlock:
    return ModelBlock(
        f"20261129T00000000000{'abcdef'.index(letter)}Z-{letter * 12}",
        letter * 64,
        letter * 64,
        letter * 64,
        Evidence(
            kind="promotion-gate",
            run_id=f"p4-gate-{letter}",
            report_sha256=letter * 64,
            eval_set_id="0" * 16,
            look_no=1,
            fresh=True,
            rrf_verdict="PASS",
        ),
    )


def _demotion(role: str, block: ModelBlock) -> Demotion:
    return Demotion(
        role=role,  # type: ignore[arg-type]
        version=block.version,
        model_sha256=block.model_sha256,
        rrf_verdict="FAIL",
        reasons=("x",),
        eval_set_id="1" * 16,
        run_id="p4-gate-run",
        report_sha256="2" * 64,
        look_no=1,
    )


NOW = datetime(2026, 11, 29, tzinfo=UTC)


def _ab_pointer() -> Any:
    treatment, control = _block("a"), _block("b")
    return build_pointer(
        ANOMALY,
        "share",
        served=treatment,
        experiment=experiment_of(ANOMALY, treatment, control, 3000),
        override=None,
        written_at=NOW,
    )


@pytest.mark.parametrize("failing", [("served",), ("control",), ("served", "control")])
def test_a_demotion_judges_the_arms_separately(failing: tuple[str, ...]) -> None:
    before = _ab_pointer()
    blocks = {"served": before.block(), "control": before.control_block()}
    after = demotion_pointer(
        before,
        {r: _demotion(r, blocks[r]) for r in failing},  # type: ignore[misc]
        still_restored=(),
        written_at=NOW,
    )
    assert after.action == "demotion" and [d.role for d in after.demotions] == list(failing)
    assert (after.version is None) == ("served" in failing)
    assert after.previous == previous_of(before)
    if len(failing) == 2:
        assert after.experiment is None  # both arms RRF: the experiment is removed
        return
    experiment = after.experiment
    assert experiment is not None and experiment.treatment_share_bp == 3000
    assert before.experiment is not None
    assert experiment.experiment_id != before.experiment.experiment_id
    assert experiment.experiment_id == experiment_id_of(
        ANOMALY, experiment.control_version, after.version, 3000
    )
    if failing == ("served",):
        assert experiment.control_evidence == before.experiment.control_evidence
    else:
        assert experiment.control_version is None and after.evidence == before.evidence


def test_a_demotion_without_an_experiment_and_with_a_surviving_restore() -> None:
    before = build_pointer(ANOMALY, "bootstrap", served=_block("a"), written_at=NOW)
    block = before.block()
    assert block is not None
    after = demotion_pointer(
        before, {"served": _demotion("served", block)}, still_restored=(), written_at=NOW
    )
    assert after.version is None and after.experiment is None and after.override is None
    ab = _ab_pointer()
    restored = RestoredModel(
        model_sha256="a" * 64, rrf_verdict="FAIL", eval_set_id="0" * 16, run_id="r"
    )
    kept = demotion_pointer(
        ab,
        {"control": _demotion("control", ab.control_block())},
        still_restored=(restored,),
        written_at=NOW,
    )
    assert kept.override is not None and kept.override.restored == (restored,)
    with pytest.raises(ValueError, match="failing arm"):
        demotion_pointer(ab, {}, still_restored=(), written_at=NOW)


def test_a_promotion_pointer_has_an_experiment_only_below_10000() -> None:
    old = build_pointer(ANOMALY, "bootstrap", served=_block("b"), written_at=NOW)
    full = promotion_pointer(
        ANOMALY, old, _block("a"), share_bp=10_000, control=old.block(), replaced=(),
        written_at=NOW,
    )  # fmt: skip
    assert full.experiment is None and full.previous == previous_of(old)
    against_rrf = promotion_pointer(
        ANOMALY, None, _block("a"), share_bp=2500, control=None, replaced=(), written_at=NOW
    )
    assert against_rrf.experiment is not None
    assert against_rrf.experiment.control_version is None
    assert against_rrf.previous == previous_of(None)
    assert experiment_of(ANOMALY, None, None, 5000) is None


# ------------------------------------------------------------------------ negative control
@pytest.mark.parametrize(
    ("decision", "preconditions", "expected"),
    [
        ("refuse", (True, True), "refused"),
        ("refuse", (True, False), "not_evaluable"),  # never a refusal without every P passed
        ("refuse", (), "not_evaluable"),
        ("not_evaluable", (True, True), "not_evaluable"),
        ("not_evaluable", (False,), "not_evaluable"),
        ("promote", (True, True), "satisfies_promote_rule"),
    ],
)
def test_a_negative_control_is_refused_only_with_every_precondition_passed(
    decision: Any, preconditions: tuple[bool, ...], expected: str
) -> None:
    conditions = tuple(Condition(f"P.{i}", ok, "") for i, ok in enumerate(preconditions))
    made = Decision(decision, (*conditions, Condition("A", False, "")), ())
    assert negative_control_result(made) == expected
