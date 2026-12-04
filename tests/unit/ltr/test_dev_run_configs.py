"""Pins of ``configs/ltr/collect_i2.yaml`` and ``configs/ltr/simulator_i2.yaml`` (ADR-0019 D-8).

Both are copies of the committed run configs for the index clone ``bench-medium-i2``; the tests pin
every value, show that the committed originals are unchanged in the fields that must not move, and
that the existing loaders accept the new files (no loader change was needed).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr._collect.config import (
    CollectConfigError,
    default_collect_config_path,
    load_collect_config,
)
from robosearch.ltr._dev.guards import check_index_name
from robosearch.ltr._simulation.config import (
    SimulatorConfigError,
    default_simulator_config_path,
    load_simulator_config,
    with_overrides,
)

pytestmark = pytest.mark.unit
CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "ltr"


def test_collect_i2_differs_from_collect_in_exactly_the_index_and_the_log_root() -> None:
    base = load_collect_config(default_collect_config_path()).model_dump(mode="json")
    i2 = load_collect_config(CONFIGS / "collect_i2.yaml").model_dump(mode="json")
    changed = {k for k in base if base[k] != i2[k]}
    assert changed == {"index_name", "log_root"}
    assert i2["index_name"] == "bench-medium-i2"
    assert i2["log_root"] == "logs/collect-i2"
    assert base["index_name"] == "bench-medium" and base["log_root"] == "logs/collect"


def test_collect_i2_values_are_pinned() -> None:
    assert load_collect_config(CONFIGS / "collect_i2.yaml").model_dump(mode="json") == {
        "version": 1,
        "corpus": "bench-medium",
        "index_name": "bench-medium-i2",
        "seed": 42,
        "queries_per_profile": 200,
        "checkpoint_every": 1,
        "flush_timeout_sec": 60.0,
        "log_root": "logs/collect-i2",
        "labels_root": "labels/tier1",
        "frames_root": "labels/frames",
        "max_excluded_share": 0.25,
        "dtw_prewarm": True,
        "replay": {"sample_rows": 600, "sample_queries": 60, "seed": 0, "tolerance": 1e-06},
    }


def test_the_collect_i2_index_name_is_an_allowed_clone_of_the_dev_tool() -> None:
    assert check_index_name(load_collect_config(CONFIGS / "collect_i2.yaml").index_name)


def test_simulator_i2_values_are_pinned() -> None:
    assert load_simulator_config(CONFIGS / "simulator_i2.yaml").model_dump(mode="json") == {
        "version": 1,
        "adr": "0008",
        "corpus": "bench-medium",
        "index_name": "bench-medium-i2",
        "seed": 9,
        "query_seed": 20261,
        "queries_per_profile": 1000,
        "top_k": 10,
        "max_failed_share": 0.02,
        "verify_timeout_sec": 60.0,
        "output_root": "reports/p4/sim",
        "eta_report_root": "reports/p4/eta",
        "feedback": {
            "profiles": ["sensor_anomaly_debug"],
            "sessions_per_profile": 1800,
            "long_play_max_sec": 10.0,
        },
        "swap": {
            "profiles": ["sensor_anomaly_debug"],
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


def test_simulator_i2_changes_only_what_d8_names() -> None:
    base = load_simulator_config(default_simulator_config_path()).model_dump(mode="json")
    i2 = load_simulator_config(CONFIGS / "simulator_i2.yaml").model_dump(mode="json")
    flat_base = _flat(base)
    flat_i2 = _flat(i2)
    assert {k for k in flat_base if flat_base[k] != flat_i2[k]} == {
        "index_name",
        "seed",
        "query_seed",
        "feedback.profiles",
        "feedback.sessions_per_profile",
        "swap.profiles",
    }
    assert i2["eta"] == base["eta"]  # the acceptance settings are unchanged
    assert i2["swap"]["impressions"] == 22000


def test_the_committed_simulator_config_is_unchanged() -> None:
    cfg = load_simulator_config(default_simulator_config_path())
    assert (cfg.index_name, cfg.seed, cfg.query_seed) == ("bench-medium", 8, 20260)
    assert cfg.feedback.sessions_per_profile == 1200


def test_the_existing_loaders_still_refuse_a_bad_file(tmp_path: Path) -> None:
    bad = tmp_path / "x.yaml"
    bad.write_text("version: 1\nunknown_key: 1\n", encoding="utf-8")
    with pytest.raises(SimulatorConfigError):
        load_simulator_config(bad)
    with pytest.raises(CollectConfigError):
        load_collect_config(bad)


def test_with_overrides_still_works_on_the_i2_file() -> None:
    cfg = load_simulator_config(CONFIGS / "simulator_i2.yaml")
    assert with_overrides(cfg, seed=10).seed == 10


def _flat(obj: dict[str, object], prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in obj.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, f"{name}."))  # type: ignore[arg-type]
        else:
            out[name] = value
    return out
