"""Unit tests for ``robosearch.sim.sampler`` (P1-04): seeded Sobol / LHS domain randomization."""

from __future__ import annotations

import importlib
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.schemas.episode import MAX_RANDOM_SEED, DomainRandParams
from robosearch.sim.sampler import (
    SamplerSpec,
    load_sampler_spec,
    sample,
    sample_unit_cube,
)

qmc: Any = importlib.import_module("scipy.stats.qmc")  # scipy ships no type stubs
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPEC = REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"


def _spec(extra: dict[str, Any] | None = None) -> SamplerSpec:
    params: dict[str, Any] = {
        "mass": {"kind": "continuous", "low": 0.1, "high": 2.0},
        "friction": {"kind": "continuous", "low": 0.01, "high": 100.0, "scale": "log"},
        "n_way": {"kind": "integer", "low": 2, "high": 7},
        "robot": {"kind": "categorical", "choices": ["a", "b"]},
        "fixed": {"kind": "constant", "value": 9.81},
    }
    params.update(extra or {})
    return SamplerSpec.model_validate({"params": params})


# ----------------------------------------------------------------------------- determinism
@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_same_seed_identical_samples(method: str) -> None:
    spec = _spec()
    a = sample(spec, 37, seed=123, method=method)  # type: ignore[arg-type]
    b = sample(spec, 37, seed=123, method=method)  # type: ignore[arg-type]
    assert a == b
    c = sample(spec, 37, seed=124, method=method)  # type: ignore[arg-type]
    assert [s.params for s in a] != [s.params for s in c]


@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_generator_seed_is_equivalent_to_reproducible_input(method: str) -> None:
    spec = _spec()
    a = sample(spec, 16, seed=np.random.default_rng(5), method=method)  # type: ignore[arg-type]
    b = sample(spec, 16, seed=np.random.default_rng(5), method=method)  # type: ignore[arg-type]
    assert a == b


def test_global_numpy_state_is_not_used() -> None:
    spec = _spec()
    np.random.seed(0)  # noqa: NPY002 - deliberately perturb global state
    a = sample(spec, 8, seed=1)
    np.random.seed(999)  # noqa: NPY002
    b = sample(spec, 8, seed=1)
    assert a == b


# ----------------------------------------------------------------------------- bounds/types
@pytest.mark.parametrize("method", ["sobol", "lhs"])
@pytest.mark.parametrize("n", [1, 2, 5, 64, 100])
def test_bounds_and_types_respected(method: str, n: int) -> None:
    spec = _spec()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # scipy balance warnings must not appear
        out = sample(spec, n, seed=7, method=method)  # type: ignore[arg-type]
    assert len(out) == n
    for s in out:
        p = s.params
        assert list(p) == ["mass", "friction", "n_way", "robot", "fixed"]
        assert isinstance(p["mass"], float) and 0.1 <= p["mass"] <= 2.0
        assert isinstance(p["friction"], float) and 0.01 <= p["friction"] <= 100.0
        assert isinstance(p["n_way"], int) and 2 <= p["n_way"] <= 7
        assert p["robot"] in ("a", "b")
        assert p["fixed"] == 9.81
        assert all(math.isfinite(v) for v in p.values() if isinstance(v, float))


def test_integer_covers_inclusive_range() -> None:
    out = sample(_spec(), 128, seed=3)
    assert {s.params["n_way"] for s in out} == set(range(2, 8))


def test_log_scale_is_log_uniform() -> None:
    out = sample(_spec(), 256, seed=11)
    logs = np.log([float(s.params["friction"]) for s in out])  # type: ignore[arg-type]
    # log-uniform over [log .01, log 100]: the median of the log is near the centre (0).
    assert abs(float(np.median(logs))) < 0.3


def test_zero_samples_and_negative() -> None:
    assert sample(_spec(), 0, seed=1) == []
    with pytest.raises(ValueError, match="n must be >= 0"):
        sample(_spec(), -1, seed=1)


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError, match="method"):
        sample(_spec(), 4, seed=1, method="halton")  # type: ignore[arg-type]


def test_only_constants_needs_no_dimensions() -> None:
    spec = SamplerSpec.model_validate({"params": {"g": {"kind": "constant", "value": "x"}}})
    out = sample(spec, 3, seed=1)
    assert [s.params for s in out] == [{"g": "x"}] * 3
    assert len({s.episode_seed for s in out}) == 3


# ----------------------------------------------------------------------------- prefix property
@pytest.mark.parametrize("k", [1, 3, 8, 13, 16])
@pytest.mark.parametrize("n", [16, 17, 33, 100])
def test_sobol_prefix_stable(k: int, n: int) -> None:
    spec = _spec()
    small = sample(spec, k, seed=42, method="sobol")
    large = sample(spec, n, seed=42, method="sobol")
    assert large[:k] == small


@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_episode_seeds_independent_of_n(method: str) -> None:
    spec = _spec()
    s5 = [s.episode_seed for s in sample(spec, 5, seed=9, method=method)]  # type: ignore[arg-type]
    s50 = [s.episode_seed for s in sample(spec, 50, seed=9, method=method)]  # type: ignore[arg-type]
    assert s50[:5] == s5
    assert len(set(s50)) == 50
    assert all(0 <= v <= MAX_RANDOM_SEED for v in s50)
    other = [s.episode_seed for s in sample(spec, 5, seed=10, method=method)]  # type: ignore[arg-type]
    assert other != s5


def test_sample_index_field() -> None:
    assert [s.index for s in sample(_spec(), 6, seed=1)] == list(range(6))


# ----------------------------------------------------------------------------- quality
@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_discrepancy_lower_than_iid(method: str) -> None:
    n, d = 64, 4
    wins = 0
    for seed in range(8):
        pts = sample_unit_cube(d, n, seed=seed, method=method)  # type: ignore[arg-type]
        assert pts.shape == (n, d)
        assert (pts >= 0.0).all() and (pts < 1.0).all()
        iid = np.random.default_rng(1000 + seed).random((n, d))
        wins += qmc.discrepancy(pts) < qmc.discrepancy(iid)
    assert wins == 8


def test_categorical_bins_balanced_for_sobol() -> None:
    spec = SamplerSpec.model_validate(
        {
            "params": {
                "two": {"kind": "categorical", "choices": ["a", "b"]},
                "four": {"kind": "categorical", "choices": ["w", "x", "y", "z"]},
                "five": {"kind": "categorical", "choices": ["1", "2", "3", "4", "5"]},
            }
        }
    )
    out = sample(spec, 64, seed=5, method="sobol")
    assert set(Counter(s.params["two"] for s in out).values()) == {32}
    assert set(Counter(s.params["four"] for s in out).values()) == {16}
    five = Counter(s.params["five"] for s in out)
    assert set(five) == {"1", "2", "3", "4", "5"}
    assert max(five.values()) - min(five.values()) <= 3  # 64/5 = 12.8


# ----------------------------------------------------------------------------- spec validation
@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "continuous", "low": 1.0, "high": 1.0},
        {"kind": "continuous", "low": 2.0, "high": 1.0},
        {"kind": "continuous", "low": 0.0, "high": float("inf")},
        {"kind": "continuous", "low": float("nan"), "high": 1.0},
        {"kind": "continuous", "low": 0.0, "high": 1.0, "scale": "log"},
        {"kind": "continuous", "low": -1.0, "high": 1.0, "scale": "log"},
        {"kind": "continuous", "low": 0.0, "high": 1.0, "scale": "sqrt"},
        {"kind": "continuous", "low": 0.0, "high": 1.0, "extra": 1},
        {"kind": "integer", "low": 3, "high": 3},
        {"kind": "integer", "low": 5, "high": 2},
        {"kind": "integer", "low": 0.5, "high": 2},
        {"kind": "categorical", "choices": []},
        {"kind": "categorical", "choices": ["a", "a"]},
        {"kind": "categorical", "choices": ["a", ""]},
        {"kind": "constant", "value": float("nan")},
        {"kind": "mystery"},
    ],
)
def test_invalid_param_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SamplerSpec.model_validate({"params": {"p": bad}})


def test_empty_params_and_bad_names_rejected() -> None:
    with pytest.raises(ValidationError):
        SamplerSpec.model_validate({"params": {}})
    with pytest.raises(ValidationError):
        SamplerSpec.model_validate(
            {"params": {"Bad Name": {"kind": "continuous", "low": 0, "high": 1}}}
        )


def test_yaml_roundtrip_and_duplicate_keys(tmp_path: Path) -> None:
    good = tmp_path / "ok.yaml"
    good.write_text(
        "params:\n  a: {kind: continuous, low: 0.0, high: 1.0}\n"
        "  b: {kind: categorical, choices: [x, y]}\n",
        encoding="utf-8",
    )
    spec = load_sampler_spec(good)
    assert list(spec.params) == ["a", "b"]
    dup = tmp_path / "dup.yaml"
    dup.write_text(
        "params:\n  a: {kind: continuous, low: 0.0, high: 1.0}\n"
        "  a: {kind: continuous, low: 0.0, high: 2.0}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_sampler_spec(dup)
    bad = tmp_path / "bad.yaml"
    bad.write_text("params:\n  a: {kind: continuous, low: 2.0, high: 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_sampler_spec(bad)
    with pytest.raises(FileNotFoundError):
        load_sampler_spec(tmp_path / "missing.yaml")
    notmap = tmp_path / "list.yaml"
    notmap.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_sampler_spec(notmap)


# ----------------------------------------------------------------------------- default spec
def test_default_spec_loads_and_matches_episode_contract() -> None:
    spec = load_sampler_spec(DEFAULT_SPEC)
    for required in (
        "robot_model",
        "task_type",
        "ctrl_mode",
        "lighting_preset",
        "object_mass_kg",
        "surface_friction",
        "gravity_mps2",
        "disturbance_force_n",
        "joint_damping_scale",
        "controller_kp_scale",
    ):
        assert required in spec.params, required
    for method in ("sobol", "lhs"):
        for s in sample(spec, 64, seed=2026, method=method):  # type: ignore[arg-type]
            p = s.params
            # Raises when a sampled value violates the frozen Episode contract ranges.
            DomainRandParams(
                object_mass_kg=p["object_mass_kg"],  # type: ignore[arg-type]
                surface_friction=p["surface_friction"],  # type: ignore[arg-type]
                gravity_mps2=p["gravity_mps2"],  # type: ignore[arg-type]
                lighting_preset=p["lighting_preset"],  # type: ignore[arg-type]
                disturbance_force_n=p["disturbance_force_n"],  # type: ignore[arg-type]
            )
            assert p["ctrl_mode"] in {"position", "velocity", "torque", "impedance"}
            assert float(p["joint_damping_scale"]) > 0.0  # type: ignore[arg-type]
