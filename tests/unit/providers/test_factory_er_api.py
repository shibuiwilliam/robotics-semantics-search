"""``build_providers`` skips the ER tasks' api rows and refuses every other api row (P7-F5)."""

from __future__ import annotations

from typing import Any

import pytest

from robosearch.providers.factory import build_providers, er_api_task_config
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import ER_API_TASKS, ProvidersConfig, ProviderTaskConfig, Tier

pytestmark = pytest.mark.unit

_MOCK = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
_EMBED = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8)
_ER_API = ProviderTaskConfig(
    tier=Tier.API, provider="gemini_api", model="gemini-robotics-er-2-preview", budget_usd=1.0
)
_REQUIRED: dict[str, ProviderTaskConfig] = {
    "text_embed": _EMBED,
    "video_embed": _EMBED,
    "ts_embed": _EMBED,
    "captioner": _MOCK,
    "router_llm": _MOCK,
    "judge": _MOCK,
}


def _config(**rows: ProviderTaskConfig) -> ProvidersConfig:
    fields: dict[str, Any] = {**_REQUIRED, **rows}
    return ProvidersConfig(**fields)


@pytest.mark.parametrize("task", ER_API_TASKS)
def test_er_api_row_is_skipped_not_built_not_refused(task: str) -> None:
    config = _config(**{task: _ER_API})
    built = build_providers(config)
    assert task not in built
    assert set(built) == set(_REQUIRED)
    assert er_api_task_config(config, task) == _ER_API


def test_all_five_er_api_rows_at_once_leave_the_rest_built() -> None:
    config = _config(**{task: _ER_API for task in ER_API_TASKS})
    assert set(config.tasks()) == {*_REQUIRED, *ER_API_TASKS}
    assert set(build_providers(config)) == set(_REQUIRED)


@pytest.mark.parametrize("task", ["judge", "captioner", "router_llm_fallback"])
def test_other_api_rows_are_still_refused(task: str) -> None:
    api = ProviderTaskConfig(tier=Tier.API, provider="gemini_api", model="m", budget_usd=1.0)
    config = _config(**{task: api})
    with pytest.raises(ProviderUnavailableError, match="API guard"):
        build_providers(config)


def test_er_api_skip_does_not_hide_a_refused_row() -> None:
    api = ProviderTaskConfig(tier=Tier.API, provider="openai_api", model="m", budget_usd=1.0)
    config = _config(er_bench=_ER_API, judge=api)
    with pytest.raises(ProviderUnavailableError, match="judge"):
        build_providers(config)


def test_er_mock_rows_are_still_built_and_baseline_is_unchanged() -> None:
    config = _config(
        er_bench=_MOCK, er_judge=_ER_API, er_annotate=_MOCK, er_baseline=_MOCK, media_query=_MOCK
    )
    built = build_providers(config)
    assert set(built) == {*_REQUIRED, "er_bench", "er_annotate", "er_baseline", "media_query"}
    assert "er_judge" not in built
    for task in ("er_bench", "er_annotate", "er_baseline", "media_query"):
        assert built[task].info.tier is Tier.MOCK
    assert er_api_task_config(config, "er_bench") is None  # a mock row is not an api row


def test_er_api_task_config_absent_and_unknown_task() -> None:
    config = _config()
    assert all(er_api_task_config(config, task) is None for task in ER_API_TASKS)
    with pytest.raises(ValueError, match="not an ER api task"):
        er_api_task_config(config, "judge")
    with pytest.raises(ValueError, match="not an ER api task"):
        er_api_task_config(config, "er_baseline")
