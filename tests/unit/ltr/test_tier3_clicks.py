"""The simulated user's click model (ADR-0008 D-9) and its grades (D-3)."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.ltr._labels.tier3_clicks import (
    ClickModel,
    SimulatedActions,
    action_grades,
    simulate_actions,
)
from robosearch.ltr._labels.tier3_config import load_tier3_config

N = 200_000


def test_attractiveness_table() -> None:
    a = ClickModel().attractiveness(np.arange(5))
    np.testing.assert_allclose(a, [0.05, 0.11, 0.23, 0.47, 0.95])
    with pytest.raises(ValueError, match=r"0\.\.4"):
        ClickModel().attractiveness(np.array([5]))


@pytest.mark.parametrize(("rank", "eta"), [(1, 1.0), (4, 1.0), (4, 0.5), (3, 1.5)])
def test_rates_follow_the_model(rank: int, eta: float) -> None:
    rng = np.random.default_rng(1)
    grades = np.full(N, 4, np.int64)
    out = simulate_actions(grades, np.full(N, rank), rng, ClickModel(eta_true=eta))
    assert out.examined.mean() == pytest.approx(rank**-eta, abs=0.005)
    assert out.clicked.mean() == pytest.approx(rank**-eta * 0.95, abs=0.005)
    clicked = int(out.clicked.sum())
    assert out.long_play.sum() / clicked == pytest.approx(0.9, abs=0.01)
    assert out.bookmarked.sum() / clicked == pytest.approx(0.3, abs=0.01)
    assert out.exported.sum() / clicked == pytest.approx(0.2, abs=0.01)


def test_actions_need_a_click_and_the_right_grade() -> None:
    rng = np.random.default_rng(2)
    for grade, bookmark, export in ((2, 0.0, 0.0), (3, 0.3, 0.05)):
        out = simulate_actions(np.full(N, grade), np.ones(N, np.int64), rng)
        for mask in (out.long_play, out.bookmarked, out.exported):
            assert not np.any(mask & ~out.clicked)
        clicked = int(out.clicked.sum())
        assert out.bookmarked.sum() / clicked == pytest.approx(bookmark, abs=0.01)
        assert out.exported.sum() / clicked == pytest.approx(export, abs=0.005)


def test_same_seed_same_actions_and_common_random_numbers_across_eta() -> None:
    grades = np.random.default_rng(0).integers(0, 5, size=(50, 10))
    ranks = np.tile(np.arange(1, 11), (50, 1))
    runs = [
        simulate_actions(grades, ranks, np.random.default_rng(7), ClickModel(eta_true=eta))
        for eta in (1.0, 1.0, 0.5)
    ]
    np.testing.assert_array_equal(runs[0].clicked, runs[1].clicked)
    np.testing.assert_array_equal(runs[0].exported, runs[1].exported)
    # a flatter examination curve only adds examinations under the same draws
    assert np.all(runs[2].examined >= runs[0].examined)
    assert runs[2].examined.sum() > runs[0].examined.sum()


def test_grade_is_the_maximum_of_the_actions() -> None:
    t, f = True, False
    actions = SimulatedActions(
        examined=np.array([t, t, t, t, t, f]),
        clicked=np.array([t, t, t, t, f, f]),
        long_play=np.array([f, t, t, t, f, f]),
        bookmarked=np.array([f, f, t, t, f, f]),
        exported=np.array([f, f, f, t, f, f]),
    )
    grades = action_grades(actions, load_tier3_config().grades)
    np.testing.assert_array_equal(grades, [0, 1, 2, 4, 0, 0])


def test_shapes_must_agree() -> None:
    with pytest.raises(ValueError, match="same shape"):
        simulate_actions(np.zeros(3, np.int64), np.ones(2, np.int64), np.random.default_rng(0))
