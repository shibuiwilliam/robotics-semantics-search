"""IPW weights and the schemes S0..S3 (ADR-0008 D-1, D-5, D-6)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robosearch.ltr._labels.tier3_weights import (
    apply_weighting,
    effective_sample_size,
    examination_propensity,
    ips_weights,
)

GAIN = (0, 1, 3, 15, 63)
SIZES = np.array([4, 3], np.int64)
GRADES = np.array([4, 0, 1, 0, 0, 2, 0], np.int64)
RANKS = np.array([2, 1, 20, 3, 1, 4, 2], np.int64)
# raw IPS weights at eta 1, floor 0.1: row 0 (rank 2) 2, row 2 (rank 20) clipped 10, row 5 4
W0, W2, W5 = 2.0, 10.0, 4.0
MASS_Q0 = (63 * W0 + 1 * W2) / 64
MASS_Q1 = W5


def test_propensity_and_clipping() -> None:
    ranks = np.array([1, 2, 5, 10, 11, 200], np.int64)
    np.testing.assert_allclose(examination_propensity(ranks, 1.0), 1.0 / ranks)
    weights = ips_weights(ranks, 1.0, 0.1)
    np.testing.assert_allclose(weights, [1.0, 2.0, 5.0, 10.0, 10.0, 10.0])
    assert weights.max() <= 10.0 and weights.min() >= 1.0
    np.testing.assert_allclose(ips_weights(ranks, 0.0, 0.1), 1.0)  # no position bias
    np.testing.assert_allclose(ips_weights(np.array([4]), 0.5, 0.1), [2.0])
    np.testing.assert_allclose(ips_weights(np.array([50]), 3.0, 0.25), [4.0])


@pytest.mark.parametrize(
    ("ranks", "eta", "floor"),
    [
        (np.array([0]), 1.0, 0.1),  # NOT_DISPLAYED has no propensity
        (np.array([1.5]), 1.0, 0.1),
        (np.array([1]), -0.1, 0.1),
        (np.array([1]), float("nan"), 0.1),
        (np.array([1]), 1.0, 0.0),
        (np.array([1]), 1.0, 1.1),
    ],
)
def test_invalid_propensity_inputs(ranks: np.ndarray, eta: float, floor: float) -> None:
    with pytest.raises(ValueError, match=r"rank|eta|floor"):
        ips_weights(ranks, eta, floor)


def test_effective_sample_size() -> None:
    assert effective_sample_size(np.ones(7)) == pytest.approx(7.0)
    assert effective_sample_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert effective_sample_size(np.zeros(0)) == 0.0


def _apply(scheme: Any) -> Any:
    return apply_weighting(SIZES, GRADES, RANKS, scheme=scheme, eta=1.0, floor=0.1, label_gain=GAIN)


def test_s0_is_unweighted() -> None:
    out = _apply("S0")
    np.testing.assert_array_equal(out.rows, np.arange(7))
    np.testing.assert_array_equal(out.query, [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(out.subgroup, -1)
    np.testing.assert_array_equal(out.weight, 1.0)


def test_s1_weights_positive_rows_with_mean_one() -> None:
    out = _apply("S1")
    mean = (W0 + W2 + W5) / 3
    expected = np.ones(7)
    expected[[0, 2, 5]] = np.array([W0, W2, W5]) / mean
    np.testing.assert_allclose(out.weight, expected)
    assert out.weight[[0, 2, 5]].mean() == pytest.approx(1.0)
    np.testing.assert_array_equal(out.weight[[1, 3, 4, 6]], 1.0)  # negatives stay at 1


def test_s2_one_gain_weighted_weight_per_query_with_mean_mass_one() -> None:
    out = _apply("S2")
    mean = (MASS_Q0 + MASS_Q1) / 2
    expected = np.array([MASS_Q0] * 4 + [MASS_Q1] * 3) / mean
    np.testing.assert_allclose(out.weight, expected)
    assert (out.weight[0] + out.weight[4]) / 2 == pytest.approx(1.0)
    assert out.summary.normaliser == pytest.approx(mean)
    assert out.summary.n_units == 2
    assert out.summary.max_weight == pytest.approx(max(MASS_Q0, MASS_Q1) / mean)


def test_s3_one_group_per_positive_with_the_negatives() -> None:
    out = _apply("S3")
    mean = (MASS_Q0 + MASS_Q1) / 2
    # query 0: positive 0 + negatives 1, 3; positive 2 + negatives 1, 3. query 1: 5 + 4, 6
    np.testing.assert_array_equal(out.rows, [0, 1, 3, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(out.query, [0] * 6 + [1] * 3)
    np.testing.assert_array_equal(out.subgroup, [0, 0, 0, 1, 1, 1, 0, 0, 0])
    first = W0 * 63 / 64 / mean
    second = W2 * 1 / 64 / mean
    third = W5 / mean
    np.testing.assert_allclose(out.weight, [first] * 3 + [second] * 3 + [third] * 3)
    # the groups of one query add up to its S2 mass; the mean query mass is 1
    assert first + second == pytest.approx(MASS_Q0 / mean)
    assert (first + second + third) / 2 == pytest.approx(1.0)


def test_s3_query_without_negatives_gives_single_row_groups() -> None:
    out = apply_weighting(
        np.array([2]),
        np.array([1, 2]),
        np.array([1, 2]),
        scheme="S3",
        eta=1.0,
        floor=0.1,
        label_gain=GAIN,
    )
    np.testing.assert_array_equal(out.rows, [0, 1])
    np.testing.assert_array_equal(out.subgroup, [0, 1])


@pytest.mark.parametrize("scheme", ["S0", "S1", "S2", "S3"])
def test_summary_reports_clipping_largest_weight_and_ess(scheme: str) -> None:
    summary = _apply(scheme).summary
    assert (summary.n_queries, summary.n_positives) == (2, 3)
    assert summary.n_clipped_positives == 1  # rank 20
    assert summary.clipped_share == pytest.approx(1 / 3)
    assert summary.max_ips_weight == 10.0
    assert summary.ess_ips == pytest.approx(16.0**2 / (4 + 100 + 16))
    assert 1.0 <= summary.ess <= summary.n_units
    assert summary.to_json()["scheme"] == scheme


def test_rank_at_the_floor_is_not_counted_as_clipped() -> None:
    out = apply_weighting(
        np.array([3]),
        np.array([1, 1, 0]),
        np.array([10, 11, 1]),
        scheme="S1",
        eta=1.0,
        floor=0.1,
        label_gain=GAIN,
    )
    assert out.summary.n_clipped_positives == 1
    assert out.summary.max_ips_weight == 10.0


@pytest.mark.parametrize(
    ("sizes", "grades", "ranks", "gain", "match"),
    [
        ([2], [0, 0], [1, 2], GAIN, "positive row"),
        ([2], [1, 0], [0, 2], GAIN, "1-based"),
        ([3], [1, 0], [1, 2], GAIN, "shape"),
        ([2], [1, 0], [1, 2], (0, 0, 3, 15, 63), "positive label_gain"),
        ([2], [5, 0], [1, 2], GAIN, "label_gain"),
        ([], [], [], GAIN, "group_sizes"),
    ],
)
def test_invalid_weighting_inputs(
    sizes: list[int],
    grades: list[int],
    ranks: list[int],
    gain: tuple[int, ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        apply_weighting(
            np.array(sizes, np.int64),
            np.array(grades, np.int64),
            np.array(ranks, np.int64),
            scheme="S2",
            eta=1.0,
            floor=0.1,
            label_gain=gain,
        )
