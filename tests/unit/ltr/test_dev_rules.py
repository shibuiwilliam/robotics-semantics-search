"""The decision rules of the development tool (ADR-0019 D-5, D-6, D-9) as pure functions."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from robosearch.ltr._dev.rules import (
    CANDIDATE_ORDER,
    confirm_ja_candidate,
    decide_augmentation,
    evaluate_s1,
    evaluate_s3,
    select_ja_candidate,
)
from robosearch.ltr._eval.bootstrap import BootstrapResult
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit

PROFILES = [p.value for p in RankingProfile]
ANOMALY = "sensor_anomaly_debug"
MINING = "training_data_mining"
METRICS = ("ndcg@10", "mrr")


def _deltas(
    over: Mapping[str, float | None] | None = None, *, default: float = 0.0
) -> dict[str, dict[str, float | None]]:
    """``{profile: {metric: mean delta}}`` with overrides keyed ``<profile>__<metric>``."""
    out: dict[str, dict[str, float | None]] = {p: {m: default for m in METRICS} for p in PROFILES}
    for key, value in (over or {}).items():
        profile, metric = key.split("__")
        out[profile][{"ndcg": "ndcg@10", "mrr": "mrr"}[metric]] = value
    return out


def _boot(mean: float, lo: float | None = None, hi: float | None = None) -> BootstrapResult:
    return BootstrapResult(
        mean, mean - 0.02 if lo is None else lo, mean + 0.02 if hi is None else hi, 100, 40
    )


# ------------------------------------------------------------------------------ D-5 selection
def test_candidate_order_is_j1_j2_j3() -> None:
    assert CANDIDATE_ORDER == ("J1", "J2", "J3")


def test_the_eligible_candidate_with_the_largest_mining_mrr_delta_is_chosen() -> None:
    sel = select_ja_candidate(
        {
            "J1": _deltas({f"{MINING}__mrr": 0.02}),
            "J2": _deltas({f"{MINING}__mrr": 0.05}),
            "J3": _deltas({f"{MINING}__mrr": 0.03}),
        }
    )
    assert sel.chosen == "J2"
    assert sel.eligible == ("J1", "J2", "J3")


def test_a_ties_goes_to_the_earlier_candidate() -> None:
    same = _deltas({f"{MINING}__mrr": 0.04})
    assert select_ja_candidate({"J1": same, "J2": same, "J3": same}).chosen == "J1"
    assert select_ja_candidate({"J2": same, "J3": same}).chosen == "J2"
    sel = select_ja_candidate(
        {"J1": _deltas(), "J2": same, "J3": same}  # J1 has delta 0: not the largest
    )
    assert sel.chosen == "J2"


def test_minus_one_hundredth_is_inclusive_for_the_other_six_means() -> None:
    cells = [
        (p, m)
        for p in PROFILES
        for m in ("ndcg", "mrr")
        if p != ANOMALY and (p, m) != (MINING, "mrr")  # anomaly: >= 0; mining MRR: maximised
    ]
    assert len(cells) == 5
    for profile, metric in cells:
        at = _deltas({f"{MINING}__mrr": 0.05, f"{profile}__{metric}": -0.01})
        assert select_ja_candidate({"J1": at}).chosen == "J1", (profile, metric)
        below = _deltas({f"{MINING}__mrr": 0.05, f"{profile}__{metric}": -0.0100001})
        sel = select_ja_candidate({"J1": below})
        assert sel.chosen is None and sel.eligible == (), (profile, metric)


def test_the_mining_mrr_mean_is_also_bounded_below_by_minus_one_hundredth() -> None:
    sel = select_ja_candidate({"J1": _deltas({f"{MINING}__mrr": -0.0100001})})
    assert sel.eligible == ()
    sel = select_ja_candidate({"J1": _deltas({f"{MINING}__mrr": -0.01})})
    assert sel.eligible == ("J1",) and sel.chosen is None  # eligible, but not > 0


def test_both_anomaly_deltas_must_be_non_negative() -> None:
    for metric in ("ndcg", "mrr"):
        ok = _deltas({f"{MINING}__mrr": 0.05, f"{ANOMALY}__{metric}": 0.0})
        assert select_ja_candidate({"J1": ok}).chosen == "J1"
        bad = _deltas({f"{MINING}__mrr": 0.05, f"{ANOMALY}__{metric}": -1e-9})
        sel = select_ja_candidate({"J1": bad})
        assert sel.chosen is None
        assert any("sensor_anomaly_debug" in r for r in sel.reasons["J1"])


def test_no_eligible_candidate_means_no_fix() -> None:
    bad = _deltas({f"{MINING}__mrr": 0.05, f"{ANOMALY}__mrr": -0.5})
    sel = select_ja_candidate({"J1": bad, "J2": bad, "J3": bad})
    assert sel.chosen is None and sel.eligible == ()
    assert "no candidate is eligible" in sel.reason


def test_eligible_but_no_positive_mining_mrr_delta_is_no_fix() -> None:
    sel = select_ja_candidate({"J1": _deltas(), "J2": _deltas({f"{MINING}__mrr": -0.005})})
    assert sel.eligible == ("J1", "J2")
    assert sel.chosen is None
    assert "> 0" in sel.reason


def test_an_undefined_mean_makes_a_candidate_ineligible() -> None:
    sel = select_ja_candidate(
        {"J1": _deltas({f"{MINING}__mrr": 0.05, "scene_discovery__ndcg": None})}
    )
    assert sel.chosen is None and "undefined" in sel.reasons["J1"][0]


def test_a_missing_candidate_is_just_not_considered_but_unknown_ids_are_refused() -> None:
    assert select_ja_candidate({"J3": _deltas({f"{MINING}__mrr": 0.01})}).chosen == "J3"
    with pytest.raises(ValueError, match="J9"):
        select_ja_candidate({"J9": _deltas()})


# ---------------------------------------------------------------------------- D-5 confirmation
def _stats(
    mean: float = 0.0,
    lo: float = -0.02,
    hi: float = 0.02,
    over: Mapping[str, BootstrapResult] | None = None,
) -> dict[str, dict[str, BootstrapResult | None]]:
    out: dict[str, dict[str, BootstrapResult | None]] = {
        p: {m: _boot(mean, lo, hi) for m in METRICS} for p in PROFILES
    }
    for key, value in (over or {}).items():
        profile, metric = key.split("__")
        out[profile][{"ndcg": "ndcg@10", "mrr": "mrr"}[metric]] = value
    return out


def _confirmed_base() -> dict[str, BootstrapResult]:
    return {
        f"{MINING}__mrr": _boot(0.03, 0.005, 0.06),
        f"{MINING}__ndcg": _boot(0.0, -0.01, 0.01),
    }


def test_confirmation_passes_when_a_to_c_hold() -> None:
    c = confirm_ja_candidate(_stats(over=_confirmed_base()))
    assert c.confirmed
    assert {x.name for x in c.conditions} == {"a", "b", "c"}


def test_condition_a_needs_a_positive_mining_mrr_lower_bound() -> None:
    base = _confirmed_base() | {f"{MINING}__mrr": _boot(0.03, 0.0, 0.06)}  # bound 0: fails
    c = confirm_ja_candidate(_stats(over=base))
    assert not c.confirmed and not next(x for x in c.conditions if x.name == "a").ok


def test_condition_a_needs_a_non_negative_mining_ndcg_mean() -> None:
    base = _confirmed_base() | {f"{MINING}__ndcg": _boot(-0.0001, -0.02, 0.02)}
    c = confirm_ja_candidate(_stats(over=base))
    assert not c.confirmed and not next(x for x in c.conditions if x.name == "a").ok
    base0 = _confirmed_base() | {f"{MINING}__ndcg": _boot(0.0, -0.02, 0.02)}
    assert confirm_ja_candidate(_stats(over=base0)).confirmed  # mean 0 is allowed


def test_condition_b_mean_floor_is_inclusive_and_upper_bound_must_reach_zero() -> None:
    at_floor = _confirmed_base() | {"scene_discovery__ndcg": _boot(-0.01, -0.03, 0.01)}
    assert confirm_ja_candidate(_stats(over=at_floor)).confirmed
    below = _confirmed_base() | {"scene_discovery__ndcg": _boot(-0.0100001, -0.03, 0.01)}
    c = confirm_ja_candidate(_stats(over=below))
    assert not c.confirmed and not next(x for x in c.conditions if x.name == "b").ok
    # interval upper bound exactly 0 is allowed (>= 0), below 0 is a significant loss
    zero_hi = _confirmed_base() | {"sim_config_match__mrr": _boot(-0.005, -0.03, 0.0)}
    assert confirm_ja_candidate(_stats(over=zero_hi)).confirmed
    neg_hi = _confirmed_base() | {"sim_config_match__mrr": _boot(-0.005, -0.03, -1e-9)}
    c2 = confirm_ja_candidate(_stats(over=neg_hi))
    assert not c2.confirmed and not next(x for x in c2.conditions if x.name == "b").ok


def test_condition_c_anomaly_means_never_negative() -> None:
    for metric in ("ndcg", "mrr"):
        neg = _confirmed_base() | {f"{ANOMALY}__{metric}": _boot(-0.001, -0.01, 0.01)}
        c = confirm_ja_candidate(_stats(over=neg))
        assert not c.confirmed
        assert not next(x for x in c.conditions if x.name == "c").ok
        # (b) alone would allow -0.001
        assert next(x for x in c.conditions if x.name == "b").ok


def test_an_undefined_statistic_fails_the_confirmation() -> None:
    stats = _stats(over=_confirmed_base())
    stats[ANOMALY]["mrr"] = None
    c = confirm_ja_candidate(stats)
    assert not c.confirmed


# --------------------------------------------------------------------------------- S1 and S3
def _s1_inputs(
    ndcg: tuple[float, float, float] = (0.05, 0.01, 0.09),
    mrr: tuple[float, float, float] = (0.04, 0.005, 0.08),
) -> dict[str, BootstrapResult | None]:
    return {"ndcg@10": _boot(*ndcg), "mrr": _boot(*mrr)}


def test_s1_passes_with_positive_means_bounds_and_twin() -> None:
    r = evaluate_s1(_s1_inputs(), {"ndcg@10": _boot(0.01), "mrr": _boot(0.02)})
    assert r.status == "pass"


def test_s1_boundaries_are_strict() -> None:
    twin = {"ndcg@10": _boot(0.01), "mrr": _boot(0.02)}
    assert evaluate_s1(_s1_inputs(ndcg=(0.05, 0.0, 0.1)), twin).status == "fail"  # bound 0
    assert evaluate_s1(_s1_inputs(mrr=(0.0, -0.01, 0.1)), twin).status == "fail"  # mean 0
    twin_zero = {"ndcg@10": _boot(0.0), "mrr": _boot(0.02)}
    assert evaluate_s1(_s1_inputs(), twin_zero).status == "fail"  # twin mean must be > 0


def test_s1_without_a_twin_is_not_evaluable() -> None:
    assert evaluate_s1(_s1_inputs(), None).status == "not_evaluable"
    assert evaluate_s1({"ndcg@10": None, "mrr": _boot(0.1)}, {"ndcg@10": _boot(0.1)}).status in (
        "not_evaluable",
    )


def test_s3_needs_both_interval_upper_bounds_at_least_zero() -> None:
    ok = {"ndcg@10": _boot(-0.02, -0.05, 0.0), "mrr": _boot(0.0, -0.03, 0.03)}
    assert evaluate_s3(ok).status == "pass"
    bad = {"ndcg@10": _boot(-0.05, -0.08, -0.001), "mrr": _boot(0.0, -0.03, 0.03)}
    assert evaluate_s3(bad).status == "fail"
    assert evaluate_s3({"ndcg@10": None, "mrr": _boot(0.0)}).status == "not_evaluable"


# ------------------------------------------------------------------------------ D-6 adoption
def test_adoption_needs_a_positive_ndcg_lower_bound_and_s1() -> None:
    s1_pass = evaluate_s1(_s1_inputs(), {"ndcg@10": _boot(0.01), "mrr": _boot(0.02)})
    assert decide_augmentation(_boot(0.04, 0.01, 0.07), s1_pass).adopted
    assert not decide_augmentation(_boot(0.04, 0.0, 0.07), s1_pass).adopted  # bound 0: no
    s1_fail = evaluate_s1(_s1_inputs(ndcg=(0.05, 0.0, 0.1)), {"ndcg@10": _boot(1), "mrr": _boot(1)})
    adoption = decide_augmentation(_boot(0.04, 0.01, 0.07), s1_fail)
    assert not adoption.adopted and any("S1" in r for r in adoption.reasons)
    assert not decide_augmentation(None, s1_pass).adopted
