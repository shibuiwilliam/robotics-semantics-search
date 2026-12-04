"""``configs/ltr/eval.yaml`` equals the frozen ADR-0009 values; spans come from their sources.

A change to any value below is a new ADR dated before the result it affects (ADR-0009 D6 "Frozen").
ADR-0012 (the user's G3 revision) changed ONLY the verdict rule: ``g3_rule`` and the harm-guard
margin ``t2_no_harm.ci_upper_min`` (exactly zero); every other pin below is the ADR-0009 value.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from robosearch.ltr._eval.config import (
    EvalConfigError,
    default_eval_config_path,
    eval_config_sha256,
    load_eval_config,
    load_spans,
)
from robosearch.ltr._eval.verdict import DEFAULT_T2_CI_UPPER_MIN, RULES
from robosearch.ltr._labels.tier1_config import load_tier1_config

pytestmark = pytest.mark.unit


def _dump(obj: object) -> str:
    return yaml.safe_dump(obj)  # pyright: ignore[reportUnknownMemberType]


def test_every_adr_setting_is_pinned() -> None:
    cfg = load_eval_config()
    assert cfg.adr == "0009"
    assert cfg.relevance_threshold == 3  # D2: grade >= 3 for MRR and Recall
    assert cfg.mrr_diagnostic_threshold == 4
    assert cfg.ndcg_k == 10
    assert cfg.recall_k == 50
    assert cfg.top_k_eval == 50  # D1.4
    assert cfg.tau == 0.10  # D3 parameter error
    assert cfg.min_queries == 50  # D1.8
    assert cfg.min_coverage == 0.95  # D5.3
    assert cfg.max_empty_pool_share == 0.15  # D1.7 amended by ADR-0009 addendum A1
    assert (cfg.bootstrap.B, cfg.bootstrap.seed_prefix, cfg.bootstrap.ci) == (10_000, 0, 0.95)
    assert cfg.diversity.list_k == 10
    assert cfg.diversity.random_pairs == 100_000
    assert cfg.diversity.gain_target == 0.20


def test_adr_0012_rule_and_margin_are_pinned() -> None:
    cfg = load_eval_config()
    assert cfg.g3_rule == "adr-0012-rev1"  # the harness default for new runs (ADR-0012 D-7.1)
    assert cfg.t2_no_harm.ci_upper_min == 0.0  # margin zero: no tolerance, no minimum effect
    assert cfg.t2_no_harm.ci_upper_min == DEFAULT_T2_CI_UPPER_MIN  # verdict.py constant agrees
    assert cfg.adr == "0009"  # the report schema / metric definitions are still ADR-0009's


def test_the_rule_names_of_the_config_are_the_verdict_rules() -> None:
    import typing

    from robosearch.ltr._eval.config import EvalConfig

    literal = typing.get_args(EvalConfig.model_fields["g3_rule"].annotation)
    assert tuple(literal) == RULES


def test_targets_and_latency_protocol_are_pinned() -> None:
    cfg = load_eval_config()
    t = cfg.targets
    assert t.scene_discovery_ndcg10 == 0.80
    assert t.sensor_anomaly_recall50 == 0.90
    assert t.sensor_anomaly_mrr == 0.75
    assert t.training_data_mining_div_gain == 0.20
    assert t.training_data_mining_corrupted == 0.0
    assert t.latency_p95_ms == {
        "scene_discovery": 300,
        "sensor_anomaly_debug": 800,
        "sim_config_match": 150,
        "training_data_mining": None,
    }
    assert t.dtw_p95_ms == 250
    lat = cfg.latency
    assert (lat.min_samples, lat.min_passes, lat.production_top_k) == (100, 2, 20)
    assert lat.percentile_method == "higher"
    assert lat.max_load_avg_start == 2.0  # the adr-0009-load limit did not move (ADR-0020)
    assert lat.dtw_min_candidates == 200
    # the bounded wait for the preconditions (ADR-0020 item 3: raised from 300 to 1800 s)
    assert (lat.settle_max_wait_sec, lat.settle_poll_sec) == (1800.0, 5.0)
    # the judgments of the evidence run p3-eval-cf330fdf543c
    assert cfg.inputs.tier2.qrels_dir == "labels/tier2/qrels/v5"
    assert cfg.inputs.tier2.queries_sha256 == (
        "8a4530259ab1b8b6e7a7322ff3be835eb75506883592be87b881504f1beac0b2"
    )


def test_the_adr_0020_validity_keys_are_pinned() -> None:
    """ADR-0020 (option B, D-060): the new keys; no target and no load limit moved."""
    lat = load_eval_config().latency
    assert lat.validity_rule == "adr-0020-v1"
    assert lat.accepted_validity_rules == ("adr-0009-load", "adr-0020-v1")
    hc = lat.host_cpu
    assert hc.sample_interval_sec == 1.0
    assert hc.pre_window_sec == 60.0
    assert hc.max_host_busy_mean == 0.40  # D-061 (ADR-0020 proposed 0.25)
    assert hc.min_sample_coverage == 0.90
    assert hc.excluded_process_patterns == ("pytest",)
    assert (hc.expected_samples(), hc.min_samples()) == (60, 54)  # 54 of 60
    assert lat.max_load_avg_start == 2.0


def test_the_validity_rule_names_are_the_gate_rules() -> None:
    import typing

    from robosearch.ltr._eval.config import VALIDITY_RULE_NAMES, ValidityRule
    from robosearch.ltr._eval.latency_gate import VALIDITY_LEGACY, VALIDITY_V1

    assert typing.get_args(ValidityRule) == VALIDITY_RULE_NAMES == (VALIDITY_LEGACY, VALIDITY_V1)


def _latency_variant(tmp_path: Path, **over: object) -> Path:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    for dotted, value in over.items():
        node = raw["latency"]
        *parents, leaf = dotted.split("__")
        for name in parents:
            node = node[name]
        node[leaf] = value
    path = tmp_path / "eval.yaml"
    path.write_text(_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "over",
    [
        {"validity_rule": "adr-9999"},
        {"accepted_validity_rules": ["adr-0009-load"]},  # the rule in force must be accepted
        {"accepted_validity_rules": []},
        {"accepted_validity_rules": ["adr-0020-v1", "adr-0020-v1"]},
        {"accepted_validity_rules": ["adr-0020-v1", "adr-0020-v2"]},
        {"host_cpu__max_host_busy_mean": 0.0},
        {"host_cpu__max_host_busy_mean": 1.01},
        {"host_cpu__min_sample_coverage": 0.0},
        {"host_cpu__min_sample_coverage": 1.5},
        {"host_cpu__sample_interval_sec": 0.0},
        {"host_cpu__sample_interval_sec": 5.5},
        {"host_cpu__pre_window_sec": 9.0},
        {"host_cpu__pre_window_sec": 601.0},
        {"host_cpu__excluded_process_patterns": []},
        {"host_cpu__excluded_process_patterns": [""]},
        {"host_cpu__surprise": 1},
        {"settle_max_wait_sec": 3601.0},  # the loader bound of 3600 is unchanged
    ],
)
def test_out_of_bounds_validity_settings_are_rejected(
    tmp_path: Path, over: dict[str, object]
) -> None:
    with pytest.raises(EvalConfigError):
        load_eval_config(_latency_variant(tmp_path, **over))


def test_the_legacy_rule_may_be_configured(tmp_path: Path) -> None:
    cfg = load_eval_config(_latency_variant(tmp_path, validity_rule="adr-0009-load"))
    assert cfg.latency.validity_rule == "adr-0009-load"


def test_the_settings_block_has_the_adr_keys() -> None:
    block = load_eval_config().settings_block(0.8)
    assert block.pop("t2_no_harm_ci_upper_min") == 0.0  # recorded under the rev1 rule only
    assert set(block) == {
        "relevance_threshold",
        "ndcg_k",
        "recall_k",
        "top_k_eval",
        "bootstrap",
        "tau",
        "corrupt_stability_below",
        "min_queries",
        "min_coverage",
        "max_empty_pool_share",
    }
    assert block["bootstrap"] == {"B": 10_000, "seed_prefix": 0, "ci": 0.95}


def test_the_adr_0009_settings_block_has_no_rev1_key(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    raw["g3_rule"] = "adr-0009"
    old = tmp_path / "eval.yaml"
    old.write_text(_dump(raw), encoding="utf-8")
    assert "t2_no_harm_ci_upper_min" not in load_eval_config(old).settings_block(0.8)


@pytest.mark.parametrize("missing", ["g3_rule", "t2_no_harm"])
def test_the_rule_keys_are_required(tmp_path: Path, missing: str) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    del raw[missing]
    bad = tmp_path / "eval.yaml"
    bad.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(EvalConfigError):
        load_eval_config(bad)


def test_an_unknown_rule_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    raw["g3_rule"] = "adr-9999"
    bad = tmp_path / "eval.yaml"
    bad.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(EvalConfigError):
        load_eval_config(bad)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    raw["surprise"] = 1
    bad = tmp_path / "eval.yaml"
    bad.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(EvalConfigError):
        load_eval_config(bad)


def test_the_hash_changes_with_any_value(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    raw["tau"] = 0.2
    other = tmp_path / "eval.yaml"
    other.write_text(_dump(raw), encoding="utf-8")
    assert eval_config_sha256(load_eval_config(other)) != eval_config_sha256(load_eval_config())


def test_spans_come_from_labels_and_the_dr_bounds() -> None:
    cfg = load_eval_config()
    spans = load_spans(load_tier1_config(), cfg.tau)
    assert spans.mass_log_range == pytest.approx(math.log(1.5 / 0.05))
    assert spans.friction_range == pytest.approx(1.3)
    assert spans.disturbance_range == pytest.approx(15.0)
    assert spans.corrupt_stability_below == 0.8  # labels.yaml rules.training_data_mining
    assert spans.rel_mass_tol_factor == pytest.approx(1.405, abs=1e-3)  # ADR: exp(0.1 * 3.4012)


def test_spans_refuse_dr_bounds_that_disagree_with_the_label_rule(tmp_path: Path) -> None:
    dr = tmp_path / "default.yaml"
    dr.write_text(
        "params:\n"
        "  object_mass_kg: {low: 0.05, high: 3.0}\n"
        "  surface_friction: {low: 0.2, high: 1.5}\n"
        "  disturbance_force_n: {low: 0.0, high: 15.0}\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalConfigError, match="disagree"):
        load_spans(load_tier1_config(), 0.1, dr)
