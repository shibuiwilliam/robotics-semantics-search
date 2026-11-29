"""``configs/ltr/promotion.yaml``: every value pinned to ADR-0013, nothing may be loosened."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._promotion.config import (
    default_promotion_config_path,
    load_promotion_config,
    promotion_config_sha256,
)
from robosearch.ltr._promotion.errors import PromotionConfigError

pytestmark = pytest.mark.unit

PINNED: dict[str, Any] = {
    "version": 1,
    "adr": "0013",
    "eligibility": {
        "min_tier1_defined_ndcg": 50,
        "min_tier2_evaluable": 30,
        "max_empty_pool_share": 0.15,
        "min_tier2_top10_coverage": 0.95,
    },
    "absolute": {"rule": "adr-0012-rev1", "t2_no_harm_ci_upper_min": 0.0},
    "non_regression": {
        "n1_tier1_ndcg_mean_gt": 0.0,
        "n1_tier1_ndcg_ci_lo_gt": 0.0,
        "n2_tier1_mrr_mean_ge": -0.01,
        "n2_tier1_mrr_ci_hi_ge": 0.0,
        "n3_tier2_mean_ge": -0.02,
        "n3_tier2_ci_hi_ge": 0.0,
        "n5_max_corrupted": 0,
    },
    "bootstrap": {"B": 10000, "ci": 0.95, "seed_prefix_rrf": 0, "seed_prefix_incumbent": 1},
    "looks": {"max_per_set_and_profile": 3},
    "gate_set": {
        "min_episodes": 400,
        "min_tier2_queries_per_profile": 40,
        "min_tier2_twin_pairs_per_profile": 20,
        "burned_corpora": ["bench-medium"],
        "training_run_seeds": [1003],
        "collection_seed": 42,
        "judge_partition_id": (
            "mlx-community-Qwen2.5-7B-Instruct-4bit__c26a38f6a37d0a51__tier2-judge-v2s__"
            "aff82cd2__8cdc0dc01f"
        ),
        "tier2_v1_queries": "labels/tier2/queries/v1/queries.yaml",
        "tier2_v1_queries_sha256": (
            "8a4530259ab1b8b6e7a7322ff3be835eb75506883592be87b881504f1beac0b2"
        ),
    },
    "ab": {"default_share_bp": 10000},
    "negative_control": {"shuffle_seed": 1013},
    "lock_timeout_sec": 10.0,
}


def _dump(raw: object, *, sort_keys: bool = False) -> str:
    return str(yaml.safe_dump(raw, sort_keys=sort_keys))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def test_every_value_is_the_adr_value() -> None:
    cfg = load_promotion_config()
    assert cfg.model_dump(mode="json") == PINNED


def test_the_values_shared_with_other_configs_agree() -> None:
    cfg = load_promotion_config()
    evaluation = load_eval_config()
    assert cfg.eligibility.min_tier1_defined_ndcg == evaluation.min_queries
    assert cfg.eligibility.min_tier2_top10_coverage == evaluation.min_coverage
    assert cfg.eligibility.max_empty_pool_share == evaluation.max_empty_pool_share
    assert cfg.bootstrap.B == evaluation.bootstrap.B
    assert cfg.bootstrap.ci == evaluation.bootstrap.ci
    assert cfg.bootstrap.seed_prefix_rrf == evaluation.bootstrap.seed_prefix
    assert cfg.absolute.t2_no_harm_ci_upper_min == evaluation.t2_no_harm.ci_upper_min
    assert cfg.gate_set.tier2_v1_queries_sha256 == evaluation.inputs.tier2.queries_sha256


@pytest.mark.parametrize(
    ("section", "key", "looser"),
    [
        ("eligibility", "min_tier1_defined_ndcg", 49),
        ("eligibility", "min_tier2_evaluable", 29),
        ("eligibility", "max_empty_pool_share", 0.16),
        ("eligibility", "min_tier2_top10_coverage", 0.94),
        ("absolute", "t2_no_harm_ci_upper_min", -0.001),
        ("absolute", "rule", "adr-0009"),
        ("non_regression", "n1_tier1_ndcg_mean_gt", -0.001),
        ("non_regression", "n1_tier1_ndcg_ci_lo_gt", -0.001),
        ("non_regression", "n2_tier1_mrr_mean_ge", -0.011),
        ("non_regression", "n2_tier1_mrr_ci_hi_ge", -0.001),
        ("non_regression", "n3_tier2_mean_ge", -0.021),
        ("non_regression", "n3_tier2_ci_hi_ge", -0.001),
        ("non_regression", "n5_max_corrupted", 1),
        ("bootstrap", "B", 9999),
        ("bootstrap", "ci", 0.9),
        ("bootstrap", "seed_prefix_incumbent", 0),
        ("looks", "max_per_set_and_profile", 4),
        ("gate_set", "min_episodes", 399),
        ("gate_set", "min_tier2_queries_per_profile", 39),
        ("gate_set", "min_tier2_twin_pairs_per_profile", 19),
        ("gate_set", "burned_corpora", ["bench-small"]),
        ("gate_set", "training_run_seeds", [1]),
        ("gate_set", "collection_seed", 41),
        ("ab", "default_share_bp", 5000),
    ],
)
def test_a_looser_value_is_refused(tmp_path: Path, section: str, key: str, looser: object) -> None:
    raw = yaml.safe_load(default_promotion_config_path().read_text(encoding="utf-8"))
    raw[section][key] = looser
    path = tmp_path / "promotion.yaml"
    path.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(PromotionConfigError, match=f"{key}|bench-medium"):
        load_promotion_config(path)


def test_unknown_keys_and_missing_files_are_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_promotion_config_path().read_text(encoding="utf-8"))
    raw["accept_conditional"] = True
    path = tmp_path / "promotion.yaml"
    path.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(PromotionConfigError, match="accept_conditional"):
        load_promotion_config(path)
    with pytest.raises(PromotionConfigError) as info:
        load_promotion_config(tmp_path / "absent.yaml")
    assert str(tmp_path) not in str(info.value)


def test_the_hash_follows_the_content_not_the_formatting(tmp_path: Path) -> None:
    cfg = load_promotion_config()
    raw = yaml.safe_load(default_promotion_config_path().read_text(encoding="utf-8"))
    path = tmp_path / "promotion.yaml"
    path.write_text(_dump(raw, sort_keys=True), encoding="utf-8")
    assert promotion_config_sha256(load_promotion_config(path)) == promotion_config_sha256(cfg)
    raw["looks"]["max_per_set_and_profile"] = 2  # stricter: allowed, but another rule config
    path.write_text(_dump(raw), encoding="utf-8")
    assert promotion_config_sha256(load_promotion_config(path)) != promotion_config_sha256(cfg)
