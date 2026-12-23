"""Statistics of the E1 experiment against hand-computed values (ADR-0023 A-21)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robosearch.agentic.stats import (
    bootstrap_cost_per_success,
    bootstrap_mean_difference,
    mcnemar_exact,
    paired_table,
    rng_for,
    wilson_interval,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (0, 0, 1.0),  # no discordant pair: no evidence
        (5, 0, 2 * 1 / 32),  # n=5: P(X <= 0) = 1/32
        (0, 5, 2 * 1 / 32),  # symmetric
        (1, 5, 2 * 7 / 64),  # n=6, min=1: (1 + 6) / 64
        (3, 3, 1.0),  # the two tails cover everything: capped at 1
        (10, 2, 2 * 79 / 4096),  # n=12, min=2: (1 + 12 + 66) / 4096
        (1, 0, 1.0),  # n=1: 2 * 1/2
        (8, 1, 2 * 10 / 512),  # n=9, min=1: (1 + 9) / 512
    ],
)
def test_mcnemar_exact_matches_hand_computed_binomial_tails(
    b: int, c: int, expected: float
) -> None:
    assert mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-15)


def test_mcnemar_exact_is_symmetric_bounded_and_rejects_negative_counts() -> None:
    for b in range(0, 12):
        for c in range(0, 12):
            p = mcnemar_exact(b, c)
            assert p == mcnemar_exact(c, b)
            assert 0.0 < p <= 1.0
    with pytest.raises(ValueError, match=">= 0"):
        mcnemar_exact(-1, 2)


def test_mcnemar_exact_large_counts_do_not_overflow() -> None:
    assert 0.0 < mcnemar_exact(400, 600) < 1e-3
    assert mcnemar_exact(500, 500) == 1.0


def test_paired_table_counts_the_four_cells() -> None:
    t = [True, True, False, False, True, False]
    n = [True, False, True, False, False, False]
    table = paired_table(t, n)
    assert (table.both, table.b, table.c, table.neither) == (1, 2, 1, 2)
    assert table.n == 6
    assert table.discordant == 3
    assert table.p_value() == mcnemar_exact(2, 1)
    with pytest.raises(ValueError, match="differ in length"):
        paired_table([True], [True, False])


def test_wilson_interval_matches_the_textbook_values() -> None:
    low, high = wilson_interval(50, 100)
    assert (round(low, 4), round(high, 4)) == (0.4038, 0.5962)
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-3)
    low, high = wilson_interval(10, 10)
    assert high == 1.0 and low == pytest.approx(0.7225, abs=1e-3)


def test_wilson_interval_without_evidence_is_the_whole_unit_interval() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_bootstrap_is_deterministic_and_uses_the_frozen_stream() -> None:
    x = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    y = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    first = bootstrap_mean_difference(x, y, resamples=500, rng=rng_for(7001, (7, 101)))
    again = bootstrap_mean_difference(x, y, resamples=500, rng=rng_for(7001, (7, 101)))
    other = bootstrap_mean_difference(x, y, resamples=500, rng=rng_for(7001, (7, 102)))
    assert first is not None and first == again
    assert other != first
    # hand check of the generator: same indices, recomputed here
    picks = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(7, 101))).integers(
        0, 8, size=(500, 8)
    )
    deltas = (np.asarray(x)[picks] - np.asarray(y)[picks]).mean(axis=1)
    low, high = np.quantile(deltas, [0.025, 0.975])
    assert first == (float(low), float(high))
    assert first[0] <= sum(x) / 8 - sum(y) / 8 <= first[1]


def test_bootstrap_degenerate_samples() -> None:
    ones, zeros = [1.0] * 6, [0.0] * 6
    assert bootstrap_mean_difference(ones, zeros, resamples=100, rng=rng_for(1, (7, 101))) == (
        1.0,
        1.0,
    )
    assert bootstrap_mean_difference(ones, ones, resamples=100, rng=rng_for(1, (7, 101))) == (
        0.0,
        0.0,
    )
    assert bootstrap_mean_difference([], [], resamples=100, rng=rng_for(1, (7, 101))) is None
    with pytest.raises(ValueError, match="differ in length"):
        bootstrap_mean_difference([1.0], [], resamples=10, rng=rng_for(1, (7, 101)))


def test_cost_per_success_interval_is_nan_safe() -> None:
    rng = rng_for(7001, (7, 101, 3))
    interval = bootstrap_cost_per_success(
        [0.1, 0.2, 0.1, 0.3], [True, False, True, True], resamples=300, rng=rng
    )
    assert interval is not None and all(math.isfinite(v) for v in interval)
    assert interval[0] <= interval[1]
    # no success anywhere: no ratio is defined, so no interval (never NaN)
    assert (
        bootstrap_cost_per_success([0.1, 0.2], [False, False], resamples=50, rng=rng_for(1, (7,)))
        is None
    )
    assert bootstrap_cost_per_success([], [], resamples=50, rng=rng_for(1, (7,))) is None
