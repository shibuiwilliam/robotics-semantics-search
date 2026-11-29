"""The eta estimator and its report (ADR-0008 D-9)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.ltr._labels.tier3_clicks import ClickModel, simulate_actions
from robosearch.ltr._simulation.config import EtaFitConfig, load_simulator_config
from robosearch.ltr._simulation.eta import (
    EtaReportError,
    fit_binomial,
    fit_eta,
    propensity_from_eta_report,
    rank_counts,
    read_eta_report,
    write_eta_report,
)

I64 = NDArray[np.int64]
PROVENANCE = {"run_id": "r1", "corpus": "synthetic", "manifest_sha256": "0" * 64}


def cfg(**updates: object) -> EtaFitConfig:
    raw = load_simulator_config().eta.model_dump(mode="json")
    raw.update(updates)
    return EtaFitConfig.model_validate(raw)


def synthetic_swaps(eta_true: float, n: int, seed: int) -> tuple[I64, I64]:
    """Counts of ``n`` swap impressions: uniform probe rank, probe grades from a fixed mix, clicks
    from the shared click model."""
    rng = np.random.default_rng([seed, 99])
    ranks = rng.integers(1, 11, size=n)
    grades = rng.choice(5, size=n, p=(0.45, 0.2, 0.15, 0.1, 0.1))
    actions = simulate_actions(grades, ranks, rng, ClickModel(eta_true=eta_true))
    return rank_counts(ranks.tolist(), actions.clicked.tolist(), 10)


@pytest.mark.parametrize("eta_true", [0.5, 1.0, 1.5])
def test_eta_is_recovered_within_the_tolerance(eta_true: float) -> None:
    config = cfg()
    impressions, clicks = synthetic_swaps(eta_true, 22_000, seed=8)
    fit = fit_eta(impressions, clicks, config, bootstrap_seed=(8, 5))
    assert fit.status == "ok"
    assert fit.eta is not None and fit.c is not None and fit.se_eta is not None
    assert abs(fit.eta - eta_true) <= config.tolerance, (fit.eta, fit.se_eta)
    assert 0.0 < fit.se_eta < config.tolerance
    assert 0.0 < fit.c < 1.0
    assert fit.n_impressions == 22_000 and min(fit.impressions) >= config.min_per_rank


@pytest.mark.parametrize("eta_true", [0.5, 1.0, 1.5])
def test_the_estimator_is_unbiased_and_its_standard_error_matches(eta_true: float) -> None:
    """Over 100 independent samples (not one seed): mean error near 0, bootstrap SE realistic."""
    samples = [synthetic_swaps(eta_true, 22_000, seed=s) for s in range(100)]
    n = np.stack([sample[0] for sample in samples])
    k = np.stack([sample[1] for sample in samples])
    eta, _ = fit_binomial(n, k, eta_min=0.0, eta_max=3.0)
    error = eta - eta_true
    assert abs(error.mean()) < 0.015
    assert np.mean(np.abs(error) <= 0.10) >= 0.9
    one = fit_eta(n[0], k[0], cfg(), bootstrap_seed=(1,))
    assert one.se_eta is not None
    assert 0.7 * error.std(ddof=1) < one.se_eta < 1.4 * error.std(ddof=1)


def test_exact_expected_counts_give_back_the_parameters() -> None:
    ranks = np.arange(1, 11)
    n = np.full((3, 10), 10_000_000, dtype=np.int64)
    truth = np.array([[0.3, 0.5], [0.6, 1.0], [0.2, 1.7]])  # (c, eta)
    k = np.round(n * truth[:, :1] * ranks ** -truth[:, 1:]).astype(np.int64)
    eta, c = fit_binomial(n, k, eta_min=0.0, eta_max=3.0)
    np.testing.assert_allclose(eta, truth[:, 1], atol=2e-5)
    np.testing.assert_allclose(c, truth[:, 0], atol=2e-5)


def test_the_estimate_is_the_likelihood_maximum() -> None:
    impressions, clicks = synthetic_swaps(1.2, 3000, seed=1)
    eta, c = fit_binomial(impressions[None, :], clicks[None, :], eta_min=0.0, eta_max=3.0)
    log_r = np.log(np.arange(1, 11))

    def loglik(c_: float, eta_: float) -> float:
        p = c_ * np.exp(-eta_ * log_r)
        return float(np.sum(clicks * np.log(p) + (impressions - clicks) * np.log1p(-p)))

    best = loglik(float(c[0]), float(eta[0]))
    for dc, de in ((1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3), (1e-3, 1e-3), (-1e-3, -1e-3)):
        assert loglik(float(c[0]) + dc, float(eta[0]) + de) < best


def test_bounds_are_respected() -> None:
    n = np.full(10, 5000, dtype=np.int64)
    rising = (np.arange(1, 11) * 100).astype(np.int64)  # deeper ranks clicked more: eta < 0
    low = fit_eta(n, rising, cfg(), bootstrap_seed=(1,))
    assert low.eta == 0.0
    steep = np.array([2500, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    high = fit_eta(n, steep, cfg(), bootstrap_seed=(1,))
    assert high.eta == 3.0
    all_first = np.array([5000] + [100] * 9, dtype=np.int64)  # c runs into its upper bound
    edge = fit_eta(n, all_first, cfg(), bootstrap_seed=(1,))
    assert edge.c is not None and edge.c <= 1.0 and edge.eta is not None
    assert np.isfinite(edge.eta)


def test_too_small_samples_are_reported_but_not_ok() -> None:
    impressions, clicks = synthetic_swaps(1.0, 5000, seed=2)
    fit = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(1,))
    assert fit.status == "insufficient_sessions" and fit.eta is not None
    thin = np.array([9000] * 9 + [999], dtype=np.int64)  # enough in total, one rank short
    short = fit_eta(thin, thin // 10, cfg(), bootstrap_seed=(1,))
    assert short.status == "insufficient_sessions"
    ok = np.array([9000] * 9 + [1000], dtype=np.int64)
    assert fit_eta(ok, ok // 10, cfg(), bootstrap_seed=(1,)).status == "ok"


@pytest.mark.parametrize(
    ("impressions", "clicks"),
    [
        ([2000] * 10, [0] * 10),  # no click at all
        ([20000] + [0] * 9, [100] + [0] * 9),  # one rank only: eta is not identified
        ([0] * 10, [0] * 10),
    ],
)
def test_degenerate_samples_estimate_nothing(impressions: list[int], clicks: list[int]) -> None:
    fit = fit_eta(np.array(impressions), np.array(clicks), cfg(), bootstrap_seed=(1,))
    assert (fit.status, fit.eta, fit.c, fit.se_eta) == ("degenerate", None, None, None)


def test_the_bootstrap_is_seeded() -> None:
    impressions, clicks = synthetic_swaps(1.0, 22_000, seed=3)
    a = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(8, 5))
    b = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(8, 5))
    other = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(9, 5))
    assert a == b
    assert other.eta == a.eta and other.se_eta != a.se_eta


def test_invalid_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="clicks"):
        fit_eta(np.array([1, 1]), np.array([2, 0]), cfg(), bootstrap_seed=(1,))
    with pytest.raises(ValueError, match="probe ranks"):
        rank_counts([0], [True], 10)
    with pytest.raises(ValueError, match="probe ranks"):
        rank_counts([11], [True], 10)


def test_report_round_trip_tamper_detection_and_propensity(tmp_path: Path) -> None:
    impressions, clicks = synthetic_swaps(1.5, 22_000, seed=8)
    fit = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(8, 5))
    path = tmp_path / "eta" / "r1.json"
    sha = write_eta_report(path, fit, PROVENANCE)
    first = path.read_bytes()
    assert write_eta_report(path, fit, PROVENANCE) == sha and path.read_bytes() == first
    report = read_eta_report(path)
    assert (report.status, report.eta, report.run_id, report.sha256) == ("ok", fit.eta, "r1", sha)
    document = json.loads(first)
    assert "eta_true" not in first.decode()
    assert sum(r["impressions"] for r in document["per_rank"]) == 22_000
    assert document["se_eta"] == fit.se_eta and document["bootstrap"]["seed"] == [8, 5]
    propensity = propensity_from_eta_report(path)
    assert (propensity.eta, propensity.source) == (fit.eta, "fitted")
    document["eta"] = 0.1
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(EtaReportError, match="sha256"):
        read_eta_report(path)


def test_an_unusable_report_gives_no_propensity(tmp_path: Path) -> None:
    impressions, clicks = synthetic_swaps(1.0, 500, seed=4)
    fit = fit_eta(impressions, clicks, cfg(), bootstrap_seed=(1,))
    path = tmp_path / "r.json"
    write_eta_report(path, fit, PROVENANCE)
    with pytest.raises(EtaReportError, match="insufficient_sessions"):
        propensity_from_eta_report(path)
    with pytest.raises(ValueError, match="eta_true"):
        write_eta_report(path, fit, {**PROVENANCE, "eta_true": 1.0})
    with pytest.raises(ValueError, match="provenance"):
        write_eta_report(path, fit, {"run_id": "r"})
    with pytest.raises(EtaReportError):
        read_eta_report(tmp_path / "absent.json")
