"""ADR-0012 D-7.7: the latency reranker is built without the models of ``rrf_fallback`` profiles."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from robosearch.ltr._eval.latency_run import (
    FALLBACK_RERANKER_LABEL,
    reranker_label,
    served_models,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit

FALLBACK = frozenset({"scene_discovery", "sim_config_match"})


def _resolved(with_model: set[RankingProfile]) -> Any:
    return {
        p: SimpleNamespace(profile=p, model=f"model-{p.value}" if p in with_model else None)
        for p in RankingProfile
    }


def test_fallback_profiles_are_timed_on_the_rrf_path() -> None:
    models = _resolved(set(RankingProfile))
    got = cast("dict[RankingProfile, Any]", served_models(models, FALLBACK))
    assert set(got) == {RankingProfile.sensor_anomaly_debug, RankingProfile.training_data_mining}
    assert got[RankingProfile.sensor_anomaly_debug] == "model-sensor_anomaly_debug"


def test_without_a_fallback_every_loaded_model_is_served() -> None:
    models = _resolved({RankingProfile.scene_discovery, RankingProfile.sim_config_match})
    assert set(served_models(models, frozenset())) == {
        RankingProfile.scene_discovery,
        RankingProfile.sim_config_match,
    }
    assert served_models(_resolved(set()), FALLBACK) == {}


def test_reranker_labels() -> None:
    assert FALLBACK_RERANKER_LABEL == "rrf (fallback: not served)"
    assert reranker_label(RankingProfile.scene_discovery, True, FALLBACK) == FALLBACK_RERANKER_LABEL
    assert reranker_label(RankingProfile.scene_discovery, False, FALLBACK) == (
        FALLBACK_RERANKER_LABEL
    )
    assert reranker_label(RankingProfile.sensor_anomaly_debug, True, FALLBACK) == "ltr (model)"
    assert reranker_label(RankingProfile.sensor_anomaly_debug, False, FALLBACK) == (
        "ltr (rrf mode: no model)"
    )
    assert reranker_label(RankingProfile.scene_discovery, True, frozenset()) == "ltr (model)"
