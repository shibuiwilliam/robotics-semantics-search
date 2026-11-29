"""Pins of ``configs/ltr/simulator.yaml`` and of every ``ClickModel`` default (ADR-0008 A1.8)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._labels.tier3_clicks import ClickModel
from robosearch.ltr._labels.tier3_config import load_tier3_config
from robosearch.ltr._simulation.config import (
    SimulatorConfig,
    SimulatorConfigError,
    config_sha256,
    default_simulator_config_path,
    load_simulator_config,
    with_overrides,
)
from robosearch.ltr.ship import load_ship_config

SHIPPED = ["sensor_anomaly_debug", "training_data_mining"]


def test_every_click_model_default_is_the_adr_value() -> None:
    assert asdict(ClickModel()) == {
        "eta_true": 1.0,
        "attract_base": 0.05,
        "attract_span": 0.90,
        "p_long_play": 0.9,
        "bookmark_min_grade": 3,
        "p_bookmark": 0.3,
        "p_export_grade4": 0.2,
        "p_export_grade3": 0.05,
    }


def test_every_value_of_the_repository_file_is_pinned() -> None:
    assert load_simulator_config().model_dump(mode="json") == {
        "version": 1,
        "adr": "0008",
        "corpus": "bench-medium",
        "index_name": "bench-medium",
        "seed": 8,
        "query_seed": 20260,
        "queries_per_profile": 1000,
        "top_k": 10,
        "max_failed_share": 0.02,
        "verify_timeout_sec": 60.0,
        "output_root": "reports/p4/sim",
        "eta_report_root": "reports/p4/eta",
        "feedback": {
            "profiles": SHIPPED,
            "sessions_per_profile": 1200,
            "long_play_max_sec": 10.0,
        },
        "swap": {
            "profiles": SHIPPED,
            "impressions": 22000,
            "max_rank": 10,
            "require_full_depth": True,
            "max_attempts_factor": 1.5,
        },
        "eta": {
            "min_impressions": 20000,
            "min_per_rank": 1000,
            "eta_min": 0.0,
            "eta_max": 3.0,
            "bootstrap": 1000,
            "tolerance": 0.10,
            "acceptance_eta_true": [0.5, 1.0, 1.5],
        },
    }


def test_the_file_holds_no_click_model_constant() -> None:
    text = default_simulator_config_path().read_text(encoding="utf-8")
    raw: object = yaml.safe_load(text)  # pyright: ignore[reportUnknownMemberType]
    keys: set[str] = set()
    stack: list[object] = [raw]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
                keys.add(str(key))  # pyright: ignore[reportUnknownArgumentType]
                stack.append(value)  # pyright: ignore[reportUnknownArgumentType]
    assert not keys & set(asdict(ClickModel()))


def test_run_values_agree_with_the_training_and_ship_configs() -> None:
    sim, tier3 = load_simulator_config(), load_tier3_config()
    assert (sim.eta.eta_min, sim.eta.eta_max) == (
        tier3.propensity.eta_min,
        tier3.propensity.eta_max,
    )
    assert ClickModel().eta_true == tier3.propensity.eta_default == 1.0
    assert sim.feedback.long_play_max_sec >= tier3.min_play_sec
    assert frozenset(p.value for p in sim.feedback.profiles) == load_ship_config().shipped
    assert sim.swap.impressions >= sim.eta.min_impressions
    # room for the losses of D-4 above the builder's minimum
    assert sim.feedback.sessions_per_profile >= 5 * tier3.min_queries


def test_overrides_are_validated_and_change_the_hash() -> None:
    base = load_simulator_config()
    changed = with_overrides(
        base, seed=9, feedback_sessions=3, swap_impressions=5, corpus="x", index_name="y"
    )
    assert (changed.seed, changed.feedback.sessions_per_profile) == (9, 3)
    assert (changed.swap.impressions, changed.corpus, changed.index_name) == (5, "x", "y")
    assert config_sha256(changed) != config_sha256(base)
    assert config_sha256(with_overrides(base)) == config_sha256(base)
    with pytest.raises(SimulatorConfigError):
        with_overrides(base, feedback_sessions=0)


def _mutated(**changes: Any) -> dict[str, Any]:
    raw = load_simulator_config().model_dump(mode="json")
    for dotted, value in changes.items():
        node = raw
        *parents, leaf = dotted.split("__")
        for parent in parents:
            node = node[parent]
        node[leaf] = value
    return raw


@pytest.mark.parametrize(
    "changes",
    [
        {"unknown": 1},
        {"index_name": "../elsewhere"},
        {"swap__max_rank": 11},  # deeper than top_k
        {"output_root": "/tmp/x"},
        {"eta_report_root": "../x"},
        {"eta__eta_min": 3.0},
        {"eta__acceptance_eta_true": [3.5]},
        {"feedback__profiles": ["scene_discovery", "scene_discovery"]},
        {"swap__eta_true": 0.5},
    ],
)
def test_invalid_files_are_rejected(changes: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "simulator.yaml"
    text = yaml.safe_dump(_mutated(**changes))  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SimulatorConfigError):
        load_simulator_config(path)


def test_the_loaded_model_is_frozen() -> None:
    cfg: SimulatorConfig = load_simulator_config()
    with pytest.raises(ValueError, match="frozen"):
        cfg.seed = 1  # pyright: ignore[reportAttributeAccessIssue]
