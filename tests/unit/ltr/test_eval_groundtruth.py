"""Diversity, corrupted rollouts and parameter error (ADR-0009 D3), ground truth only."""

from __future__ import annotations

import math

import pytest

from robosearch.ltr._eval.groundtruth import (
    GroundTruthIndex,
    diversity_at_k,
    in_ranges,
    is_corrupted,
    pair_distance,
    param_distance,
    random_pair_diversity,
)

from .test_eval_support import gt, sid, spans

pytestmark = pytest.mark.unit

S = spans()


def test_identical_segments_have_zero_distance_and_opposites_one() -> None:
    a = gt(sid(1))
    assert pair_distance(a, gt(sid(2)), S) == 0.0
    far = gt(
        sid(3),
        robot="ur5e_2f85",
        task="other",
        lighting="dim",
        shape="cylinder",
        phase="APPROACH",
        mass=1.5,
        friction=1.5,
        disturbance=15.0,
    )
    low = gt(sid(4), mass=0.05, friction=0.2, disturbance=0.0)
    other = gt(
        sid(5),
        robot="ur5e_2f85",
        task="other",
        lighting="dim",
        shape="cylinder",
        phase="APPROACH",
        mass=1.5,
        friction=1.5,
        disturbance=15.0,
    )
    assert pair_distance(low, other, S) == pytest.approx(1.0)  # 8 fields, all at their maximum
    assert pair_distance(a, far, S) == pair_distance(far, a, S)  # symmetric


def test_each_of_the_eight_fields_contributes_one_eighth() -> None:
    base = gt(sid(1))
    for kwargs in (
        {"robot": "ur5e_2f85"},
        {"task": "x"},
        {"lighting": "dim"},
        {"shape": "cylinder"},
        {"phase": "APPROACH"},
    ):
        assert pair_distance(base, gt(sid(2), **kwargs), S) == pytest.approx(1 / 8)  # type: ignore[arg-type]
    # numeric fields are the normalised absolute differences of the DR spans
    assert pair_distance(base, gt(sid(2), friction=0.8 + 0.65), S) == pytest.approx(0.5 / 8)
    assert pair_distance(base, gt(sid(2), disturbance=7.5), S) == pytest.approx(0.5 / 8)
    m2 = 0.5 * math.sqrt(1.5 / 0.05)  # half of the log span
    assert pair_distance(base, gt(sid(2), mass=m2), S) == pytest.approx(
        abs(math.log(m2) - math.log(0.5)) / math.log(30) / 8
    )
    # the phase is a categorical value of its own: none is a value, two nones are equal
    assert pair_distance(gt(sid(1), phase=None), gt(sid(2), phase=None), S) == 0.0
    assert pair_distance(gt(sid(1), phase=None), gt(sid(2)), S) == pytest.approx(1 / 8)


def test_missing_numeric_values_count_as_the_maximum_distance() -> None:
    assert pair_distance(gt(sid(1), mass=None), gt(sid(2)), S) == pytest.approx(1 / 8)


def test_diversity_is_the_mean_over_all_pairs_and_skipped_below_two_items() -> None:
    items = [gt(sid(1)), gt(sid(2), robot="ur5e_2f85"), gt(sid(3))]
    # pairs: (1,2)=1/8, (1,3)=0, (2,3)=1/8 -> mean 1/12
    assert diversity_at_k(items, S, 10) == pytest.approx(1 / 12)
    assert diversity_at_k(items[:1], S, 10) is None
    assert diversity_at_k([], S, 10) is None
    assert diversity_at_k(items, S, 2) == pytest.approx(1 / 8)  # only the first two


def test_div_random_is_seeded_and_a_function_of_the_set() -> None:
    pool = [gt(sid(i), mass=0.1 + 0.1 * i, robot="a" if i % 2 else "b") for i in range(1, 30)]
    a = random_pair_diversity(pool, S, 2000, seed=0)
    b = random_pair_diversity(list(reversed(pool)), S, 2000, seed=0)
    assert a == b and a is not None and 0.0 < a < 1.0
    assert a != random_pair_diversity(pool, S, 2000, seed=1)
    assert random_pair_diversity(pool[:1], S, 10, seed=0) is None


def test_corrupted_is_divergence_or_low_stability_and_missing_counts_as_corrupted() -> None:
    assert not is_corrupted(gt(sid(1), stability=1.0), 0.8)
    assert not is_corrupted(gt(sid(1), stability=0.8), 0.8)  # the threshold is exclusive
    assert is_corrupted(gt(sid(1), stability=0.79), 0.8)
    assert is_corrupted(gt(sid(1), failure="divergence", stability=1.0), 0.8)
    assert is_corrupted(gt(sid(1), stability=None), 0.8)
    # a failed but physically valid rollout is not corrupted
    assert not is_corrupted(gt(sid(1), success=False, failure="slip", stability=0.95), 0.8)


def test_param_distance_is_the_normalised_chebyshev_distance() -> None:
    target = {"object_mass_kg": 0.5, "surface_friction": 0.8}
    assert param_distance(gt(sid(1)), target, S) == 0.0
    # mass off by the factor 1.405 -> exactly tau of the DR span
    d = param_distance(gt(sid(1), mass=0.5 * 1.405), target, S)
    assert d == pytest.approx(0.1, abs=2e-4)
    # friction off by 0.13 -> 0.1 of its span, the max over the two targets
    assert param_distance(gt(sid(1), friction=0.93), target, S) == pytest.approx(0.1)
    both = param_distance(gt(sid(1), mass=0.5 * 1.405, friction=1.2), target, S)
    assert both == pytest.approx(0.4 / 1.3)  # friction dominates
    assert param_distance(gt(sid(1), mass=1.5, friction=1.5), {"object_mass_kg": 0.05}, S) == 1.0
    # the maximum does not depend on the order of the targets (Chebyshev, not a sum)
    reversed_targets = {"surface_friction": 0.8, "object_mass_kg": 0.5}
    far = gt(sid(1), mass=0.5 * 1.405, friction=1.2)
    assert param_distance(far, reversed_targets, S) == pytest.approx(0.4 / 1.3)


def test_param_distance_categorical_mismatch_and_missing_value_are_one() -> None:
    target = {"object_mass_kg": 0.5, "robot_model": "franka_panda"}
    assert param_distance(gt(sid(1), robot="ur5e_2f85"), target, S) == 1.0
    assert param_distance(gt(sid(1), mass=None), target, S) == 1.0
    assert param_distance(gt(sid(1)), {"ctrl_mode": "velocity"}, S) == 1.0
    assert param_distance(gt(sid(1)), {"task_type": "pick_and_place"}, S) == 0.0
    with pytest.raises(ValueError):
        param_distance(gt(sid(1)), {"bogus": 1.0}, S)


def test_in_ranges_for_the_tier2_in_range_rate() -> None:
    g = gt(sid(1), mass=0.5, friction=0.4)
    assert in_ranges(g, {"object_mass_kg": [0.4, 0.6], "surface_friction": [0.2, 0.45]}) is True
    assert in_ranges(g, {"object_mass_kg": [0.6, 0.9]}) is False
    assert in_ranges(g, {"params.disturbance_force_n": [0.0, 1.0]}) is True  # prefix accepted
    assert in_ranges(g, {}) is None
    assert in_ranges(gt(sid(1), mass=None), {"object_mass_kg": [0.0, 9.0]}) is False
    with pytest.raises(ValueError):
        in_ranges(g, {"colour": [0, 1]})


def test_index_fails_loudly_on_an_unknown_segment() -> None:
    idx = GroundTruthIndex({sid(1): gt(sid(1))})
    assert sid(1) in idx and len(idx) == 1
    assert idx.many([sid(1)])[0].segment_id == sid(1)
    with pytest.raises(KeyError):
        idx.get(sid(2))
