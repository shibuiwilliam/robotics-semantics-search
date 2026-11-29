"""E-B26 pipeline (ADR-0008 D-7): small 2-seed run, accept criterion, and the Probe B pin."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pytest

from robosearch.ltr._labels.tier3_config import load_tier3_config
from robosearch.ltr._labels.tier3_eb26 import (
    CONDITIONS,
    MAIN,
    EB26Spec,
    decide,
    experiment_trainer_config,
    make_seed_data,
    paired_delta,
    run_eb26,
)
from tests.unit.ltr.test_trainer_support import make_config

SMALL = EB26Spec(n_seeds=2, n_train=150, n_val=40, n_test=60)


def test_generator_follows_the_adr() -> None:
    cfg = load_tier3_config()
    data = make_seed_data(3, EB26Spec(n_train=400, n_val=10, n_test=2000), 1.0, cfg)
    assert data.x_shown.shape[1:] == (10, 6) and 0 < data.n_usable < 400
    assert sorted(set(data.ranks[0].tolist())) == list(range(1, 11))
    # the logging ranker sorts by x4: x4 falls with the displayed rank
    by_rank = np.argsort(data.ranks, axis=1)
    x4 = np.take_along_axis(data.x_shown[..., 3], by_rank, axis=1)
    assert np.all(np.diff(x4, axis=1) <= 0)
    # grades follow D-3 and every kept session has a pair
    assert set(np.unique(data.click_grades).tolist()) <= {0, 1, 2, 4}
    assert np.all(data.click_grades.max(axis=1) > data.click_grades.min(axis=1))
    share = np.bincount(data.test.grades.reshape(-1), minlength=5) / data.test.grades.size
    np.testing.assert_allclose(share, [0.55, 0.20, 0.12, 0.08, 0.05], atol=0.005)
    g = data.test.grades.reshape(-1) / 4.0
    x = data.test.x.reshape(-1, 6)
    np.testing.assert_allclose((x[:, 0] - g).std(), 0.35, atol=0.005)
    np.testing.assert_allclose((x[:, 3] - 0.3 * g).std(), 0.50, atol=0.005)


def test_seed_data_is_deterministic_and_conditions_share_the_draws() -> None:
    cfg = load_tier3_config()
    a = make_seed_data(1, SMALL, 1.0, cfg)
    b = make_seed_data(1, SMALL, 1.0, cfg)
    other = make_seed_data(1, SMALL, 0.5, cfg)
    np.testing.assert_array_equal(a.click_grades, b.click_grades)
    np.testing.assert_array_equal(a.x_shown, b.x_shown)
    np.testing.assert_array_equal(a.test.x, other.test.x)  # same draws under another eta
    assert not np.array_equal(a.x_shown, make_seed_data(2, SMALL, 1.0, cfg).x_shown)


def test_experiment_trainer_config_only_changes_threads_and_search() -> None:
    base = experiment_trainer_config()
    assert base.num_threads == 1 and base.search.max_configs == 1
    custom = make_config(num_threads=4)
    assert experiment_trainer_config(custom).num_threads == 1
    assert experiment_trainer_config(custom).num_boost_round == custom.num_boost_round


def test_two_seed_pipeline_is_deterministic_and_reports_every_variant() -> None:
    trainer = make_config()
    stage1: list[dict[str, Any]] = []
    first = run_eb26(
        SMALL, conditions=(MAIN, CONDITIONS[3]), trainer_cfg=trainer, stage1_sink=stage1.append
    )
    again = run_eb26(SMALL, conditions=(MAIN, CONDITIONS[3]), trainer_cfg=trainer)
    assert first == again
    # stage 1 (Oracle and S0 only) is handed out before any IPW scheme is computed
    assert [set(s["variants"]) for s in stage1[0]["seeds"]] == [{"Oracle", "S0"}] * 2
    assert stage1[0]["informative"] is True
    main = first["conditions"]["main"]
    assert set(main["mean_test_ndcg@10"]) == {"Oracle", "S0", "S1", "S2", "S3"}
    assert first["decision"] == main["criterion"]
    seed0 = main["seeds"][0]["variants"]
    assert seed0["S3"]["train_groups"] > seed0["S2"]["train_groups"] == seed0["S0"]["train_groups"]
    assert seed0["S0"]["train_rows"] == seed0["Oracle"]["train_rows"]
    assert seed0["S2"]["weights"]["scheme"] == "S2"
    # a condition that only changes the assumed eta reuses Oracle and S0 of the main one
    off = first["conditions"]["assumed_eta_minus_0.5"]["seeds"][0]["variants"]
    assert off["S0"] == seed0["S0"] and off["Oracle"] == seed0["Oracle"]
    assert off["S2"]["weights"]["eta"] == 0.5


def test_main_condition_must_come_first() -> None:
    with pytest.raises(ValueError, match="main"):
        run_eb26(SMALL, conditions=(CONDITIONS[1],))


# ---------------------------------------------------------------------------- accept criterion
def _values(**means: float) -> dict[str, list[float]]:
    """Per-seed values with a common seed effect, so paired deltas are exact."""
    noise = np.linspace(-0.02, 0.02, 20)
    return {k: (v + noise).tolist() for k, v in means.items()}


def test_paired_delta_is_paired_and_deterministic() -> None:
    values = _values(a=0.61, b=0.60)
    stat = paired_delta(values["a"], values["b"])
    assert stat.mean == pytest.approx(0.01)
    assert (stat.ci_low, stat.ci_high) == pytest.approx((0.01, 0.01))
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20), rng.normal(size=20)
    assert paired_delta(a, b) == paired_delta(a, b)
    assert paired_delta(a, b).ci_low < paired_delta(a, b).mean < paired_delta(a, b).ci_high


def test_not_informative_below_the_oracle_gap() -> None:
    result = decide(_values(Oracle=0.619, S0=0.60, S1=0.7, S2=0.7, S3=0.7))
    assert (result.status, result.choice) == ("not_informative", None)


@pytest.mark.parametrize(
    ("means", "choice"),
    [
        # S2 valid and nothing clearly better than S2
        ({"S1": 0.61, "S2": 0.62, "S3": 0.62}, "S2"),
        # S1 valid and clearly above S2
        ({"S1": 0.64, "S2": 0.62, "S3": 0.63}, "S1"),
        # both above S2: the best by mean
        ({"S1": 0.63, "S2": 0.62, "S3": 0.65}, "S3"),
        # S2 not valid: the valid scheme with the highest mean
        ({"S1": 0.61, "S2": 0.601, "S3": 0.62}, "S3"),
        # nothing gains 0.005 over S0
        ({"S1": 0.604, "S2": 0.603, "S3": 0.59}, None),
    ],
)
def test_accept_criterion(means: dict[str, float], choice: str | None) -> None:
    result = decide(_values(Oracle=0.70, S0=0.60, **means))
    assert result.choice == choice
    assert result.status == ("chosen" if choice else "no_valid_scheme")


def test_a_gain_with_an_interval_including_zero_is_not_valid() -> None:
    values = _values(Oracle=0.70, S0=0.60, S1=0.59, S3=0.59)
    base = np.asarray(values["S0"])
    values["S2"] = (base + np.where(np.arange(20) % 2 == 0, 0.30, -0.28)).tolist()
    result = decide(values)
    assert result.vs_s0["S2"].mean >= 0.005 and result.vs_s0["S2"].ci_low < 0
    assert result.valid["S2"] is False and result.choice is None


# ----------------------------------------------------------- LightGBM mechanism (ADR-0008 D-6)
def test_probe_b_row_weights_do_not_reach_the_pair_partners() -> None:
    """With one row per leaf each leaf is ``-w g / w h``, so per-row weights cancel: a row weight
    does not reach the pair partners and S1 is not the pairwise IPS estimator."""
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "deterministic": True,
        "force_row_wise": True,
        "learning_rate": 1.0,
        "num_leaves": 31,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "min_data_in_bin": 1,
        "lambda_l2": 0,
        "min_gain_to_split": 0,
        "label_gain": [0, 1, 3, 15, 63],
        "num_threads": 1,
        "verbosity": -1,
    }
    x = np.arange(6.0).reshape(-1, 1)
    y = [4, 2, 0, 0, 0, 0]
    init = [-0.4, 0.9, 0.3, -1.1, 0.0, 0.6]

    def fit(weight: list[float] | None) -> np.ndarray:
        data = lgb.Dataset(
            x,
            label=y,
            group=[6],
            weight=weight,
            init_score=init,
            params={"min_data_in_bin": 1, "feature_pre_filter": False, "verbosity": -1},
        )
        booster = lgb.train(params, data, num_boost_round=1)  # pyright: ignore[reportUnknownMemberType]
        return np.asarray(booster.predict(x, raw_score=True))

    plain = fit(None)
    assert np.ptp(plain) > 0.1  # the probe really fits something
    np.testing.assert_allclose(plain, fit([5.0, 2, 1, 1, 1, 1]), atol=1e-6)
