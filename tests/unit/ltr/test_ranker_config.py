"""``configs/ltr/ranker.yaml`` loader and the config accepted by ``LTRReranker``."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr._ranker.config import (
    RankerConfig,
    RankerConfigError,
    default_ranker_config_path,
    load_ranker_config,
)
from robosearch.ltr.ranker import LTRReranker


def test_repository_config_loads_and_matches_documented_defaults() -> None:
    cfg = load_ranker_config()
    assert default_ranker_config_path().name == "ranker.yaml"
    assert cfg == RankerConfig()
    assert cfg.pending_max_queries >= 1 and cfg.pending_ttl_sec > 0
    assert cfg.log_only is False
    assert cfg.on_missing_model == "rrf" and cfg.on_model_error == "raise"
    assert cfg.predict_num_threads is None


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "ranker.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "text",
    [
        "version: 1\nunknown_key: 3\n",
        "version: 2\n",
        "version: 1\npending_max_queries: 0\n",
        "version: 1\npending_ttl_sec: 0\n",
        "version: 1\npending_ttl_sec: .nan\n",
        "version: 1\nreaper_interval_sec: -1\n",
        "version: 1\non_missing_model: shrug\n",
        "version: 1\non_model_error: shrug\n",
        "version: 1\npredict_num_threads: 0\n",
        "- not\n- a mapping\n",
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(RankerConfigError):
        load_ranker_config(_write(tmp_path, text))


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(RankerConfigError):
        load_ranker_config(tmp_path / "nope.yaml")


def test_reranker_accepts_a_config_object_a_mapping_or_the_default() -> None:
    LTRReranker(config=RankerConfig(pending_max_queries=3)).close()
    LTRReranker(config={"pending_max_queries": 3}).close()
    LTRReranker().close()
    with pytest.raises(RankerConfigError):
        LTRReranker(config={"pending_max_queries": 0})
    with pytest.raises(RankerConfigError):
        LTRReranker(config={"bogus": 1})
