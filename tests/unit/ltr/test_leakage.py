"""Leakage report: static signal/feature exposures, ablation masks, empirical near-rule check."""

from __future__ import annotations

import json

import numpy as np
import pytest

from robosearch.ltr._labels.leakage import (
    FINDINGS,
    Exposure,
    Handling,
    LeakageReport,
    PairSample,
    ablation_feature_mask,
    empirical_check,
    leakage_report,
    pooled_pairs,
    render_markdown,
)
from robosearch.ltr._labels.queries import generate_queries
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier1_rules import RULE_SIGNALS
from robosearch.schemas.ltr import FEATURE_SPEC, RankingProfile, feature_names, feature_spec_hash
from tests.unit.ltr.test_labeler_tier1_corpus import make_table

P = RankingProfile
CFG = load_tier1_config()
NAMES = set(feature_names())


def test_every_finding_names_real_features_and_profiles() -> None:
    assert FINDINGS
    for f in FINDINGS:
        assert f.feature is None or f.feature in NAMES, f
        assert f.signal in {s for sigs in RULE_SIGNALS.values() for s in sigs}, f
        assert f.rationale.strip()
        if f.exposure is not Exposure.none:
            assert f.handling, f"exposure without handling: {f}"


def test_every_rule_signal_is_covered_by_the_report() -> None:
    report = leakage_report(CFG)
    covered = {(f.profile, f.signal) for f in report.findings}
    for profile, signals in RULE_SIGNALS.items():
        for signal in signals:
            assert (profile.value, signal) in covered, (profile, signal)


def test_known_direct_exposures_are_listed() -> None:
    direct = {
        (f.profile, f.signal, f.feature)
        for f in leakage_report(CFG).findings
        if f.exposure is Exposure.direct
    }
    expected = {
        ("training_data_mining", "task_success", "task_success_flag"),
        ("training_data_mining", "physics_stability_score", "physics_stability_score"),
        ("sim_config_match", "robot_model", "robot_model_exact"),
        ("sim_config_match", "ctrl_mode", "ctrl_mode_exact"),
        ("sim_config_match", "task_type", "task_type_exact"),
        ("sim_config_match", "object_mass_kg", "delta_mass_abs"),
        ("sim_config_match", "surface_friction", "delta_friction_abs"),
        ("sensor_anomaly_debug", "event_tokens", "event_levenshtein_norm"),
        ("sensor_anomaly_debug", "event_tokens", "event_jaccard"),
        ("sensor_anomaly_debug", "event_tokens", "event_order_match"),
    }
    assert expected <= direct
    indirect = {
        (f.profile, f.signal, f.feature)
        for f in leakage_report(CFG).findings
        if f.exposure is Exposure.indirect
    }
    assert ("scene_discovery", "object_shape", "bm25_entities") in indirect
    assert ("scene_discovery", "object_shape", "cos_text_video_wrist") in indirect
    assert ("scene_discovery", "object_shape", "cos_text_video_third") in indirect
    assert ("scene_discovery", "failure_mode", "cos_text_caption") in indirect
    assert ("scene_discovery", "failure_mode", "bm25_caption") in indirect


def test_report_is_machine_readable_deterministic_and_complete() -> None:
    a, b = leakage_report(CFG), leakage_report(CFG)
    assert a.to_json() == b.to_json()
    data = json.loads(a.to_json())
    for key in (
        "schema",
        "config_sha256",
        "feature_spec_hash",
        "rule_signals",
        "findings",
        "ablation_masks",
        "empirical",
        "instructions",
        "tier2_requirement",
    ):
        assert key in data
    assert data["feature_spec_hash"] == feature_spec_hash()
    assert LeakageReport.model_validate_json(a.to_json()) == a
    assert "tier 2" in data["tier2_requirement"].lower()
    assert "rrf" in data["tier2_requirement"].lower()
    assert data["empirical"]["status"] == "not_evaluated"
    assert "/Users" not in a.to_json()


PROXIES = frozenset(
    {
        "task_success_flag",
        "physics_stability_score",
        "sensor_snr_db",
        "segment_entropy",
        "anomaly_score",
        "torque_sat_ratio",
    }
)


def test_ablation_masks_are_the_direct_and_proxy_features() -> None:
    masks = {p: ablation_feature_mask(p) for p in P}
    for mask in masks.values():
        assert mask <= NAMES
    assert masks[P.training_data_mining] == PROXIES
    assert masks[P.scene_discovery] == PROXIES
    assert masks[P.sensor_anomaly_debug] == frozenset(
        {"event_jaccard", "event_levenshtein_norm", "event_order_match", "task_success_flag"}
    )
    assert masks[P.sim_config_match] == frozenset(
        {
            "robot_model_exact",
            "ctrl_mode_exact",
            "task_type_exact",
            "delta_mass_abs",
            "delta_friction_abs",
        }
    )
    report = leakage_report(CFG)
    for p in P:
        assert set(report.ablation_masks[p.value]) == set(masks[p])


def test_no_mask_is_empty_and_every_masked_name_is_in_feature_spec() -> None:
    for p in P:
        mask = ablation_feature_mask(p)
        assert mask, f"empty ablation mask for {p.value}"
        assert mask <= NAMES, sorted(mask - NAMES)
        assert set(leakage_report(CFG).ablation_masks[p.value]) <= NAMES


def test_proxy_exposure_is_explicit_and_masked() -> None:
    proxy = [f for f in FINDINGS if f.exposure is Exposure.proxy]
    assert proxy
    assert Exposure.proxy.value == "proxy"
    for f in proxy:
        assert f.feature in PROXIES, f
        assert Handling.masked_in_ablation in f.handling, f
    for profile in (P.training_data_mining, P.scene_discovery):
        names = {f.feature for f in proxy if f.profile == profile.value}
        assert {"sensor_snr_db", "segment_entropy", "anomaly_score", "torque_sat_ratio"} <= names
    # an exposure other than direct / proxy never enters a mask
    for p in P:
        masked_by = {
            f.feature
            for f in FINDINGS
            if f.profile == p.value and Handling.masked_in_ablation in f.handling
        }
        assert masked_by == ablation_feature_mask(p)
    md = render_markdown(leakage_report(CFG))
    assert "proxy" in md and "none (accepted" not in md


# ------------------------------------------------------------------------------- empirical
def _sample(n: int = 500, seed: int = 0) -> PairSample:
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 5, size=n).astype(np.int8)
    noise = rng.normal(size=n)
    return PairSample(
        profile=np.array(["training_data_mining"] * n),
        label=label,
        features={
            "task_success_flag": label.astype(np.float64) + 0.01 * noise,
            "sensor_snr_db": noise,
            "anomaly_score": np.zeros(n),
            "segment_entropy": -label.astype(np.float64),
        },
    )


def test_empirical_flags_near_rule_features_only() -> None:
    res = empirical_check(_sample(), near_rule_abs_rho=0.8)
    by = {(r.profile, r.feature): r for r in res.rows}
    assert by[("training_data_mining", "task_success_flag")].near_rule
    assert by[("training_data_mining", "task_success_flag")].spearman == pytest.approx(
        1.0, abs=0.05
    )
    assert by[("training_data_mining", "segment_entropy")].near_rule  # |rho| counts, sign does not
    assert by[("training_data_mining", "segment_entropy")].spearman == pytest.approx(-1.0)
    assert not by[("training_data_mining", "sensor_snr_db")].near_rule
    const = by[("training_data_mining", "anomaly_score")]
    assert const.spearman is None and not const.near_rule  # constant feature: undefined, not NaN
    flagged = {(r.profile, r.feature) for r in res.near_rule}
    assert flagged == {
        ("training_data_mining", "task_success_flag"),
        ("training_data_mining", "segment_entropy"),
    }
    assert "text_feature_not_provided" not in json.dumps(res.model_dump(mode="json"))


def test_empirical_threshold_and_missing_features_and_determinism() -> None:
    s = _sample()
    strict = empirical_check(s, near_rule_abs_rho=0.999999)
    assert not [r for r in strict.near_rule if r.feature == "task_success_flag"]
    res = empirical_check(s, near_rule_abs_rho=0.8)
    assert set(res.not_evaluated) == NAMES - set(s.features)
    assert res.model_dump_json() == empirical_check(s, near_rule_abs_rho=0.8).model_dump_json()
    with pytest.raises(ValueError):
        empirical_check(
            PairSample(profile=np.array(["x"]), label=np.zeros(2, dtype=np.int8), features={}),
            near_rule_abs_rho=0.8,
        )
    with pytest.raises(ValueError):
        empirical_check(s, near_rule_abs_rho=1.5)


def test_empirical_subsampling_is_deterministic_and_capped() -> None:
    s = _sample(3000)
    a = empirical_check(s, near_rule_abs_rho=0.8, max_pairs_per_profile=500, seed=1)
    b = empirical_check(s, near_rule_abs_rho=0.8, max_pairs_per_profile=500, seed=1)
    c = empirical_check(s, near_rule_abs_rho=0.8, max_pairs_per_profile=500, seed=2)
    assert a == b and max(r.n for r in a.rows) == 500
    assert [r.spearman for r in a.rows] != [r.spearman for r in c.rows]


def test_pooled_pairs_and_report_with_static_proxies() -> None:
    table = make_table(60, with_stats=True)
    qs = generate_queries(table, CFG, seed=3, per_profile={p: 15 for p in P})
    sample = pooled_pairs(table, qs, CFG, seed=0)
    assert sample.label.shape[0] == sample.profile.shape[0] > 1000
    assert {"task_success_flag", "physics_stability_score", "sensor_snr_db"} <= set(sample.features)
    report = leakage_report(CFG, pairs=sample)
    emp = report.empirical
    assert emp.status == "evaluated"
    rows = {(r.profile, r.feature): r for r in emp.rows}
    mining = rows[("training_data_mining", "task_success_flag")]
    assert mining.spearman is not None and mining.spearman > 0.3
    # features that need ltr/features.py are reported as not evaluated, never silently dropped
    assert "bm25_caption" in emp.not_evaluated
    md = render_markdown(report)
    assert "task_success_flag" in md and "Tier 2" in md
    assert "near-rule" in md.lower()


def test_markdown_lists_every_profile_and_instruction() -> None:
    md = render_markdown(leakage_report(CFG))
    for p in P:
        assert p.value in md
    assert "only beats" in md.lower() or "only beat" in md.lower()
    assert "masked in ablation" in md.lower()
    assert len(FEATURE_SPEC) > 0


def test_video_cosine_findings_share_exposure_and_handling() -> None:
    by_feature = {
        f.feature: f
        for f in FINDINGS
        if f.profile == "scene_discovery" and f.signal == "object_shape"
    }
    wrist, third = by_feature["cos_text_video_wrist"], by_feature["cos_text_video_third"]
    assert (third.exposure, third.handling) == (wrist.exposure, wrist.handling)
    assert third.exposure is Exposure.indirect
    assert third.handling == (Handling.accepted_by_design,)
    mask = ablation_feature_mask(RankingProfile.scene_discovery)
    assert "cos_text_video_third" not in mask  # indirect findings are never masked
    assert "cos_text_video_wrist" not in mask
