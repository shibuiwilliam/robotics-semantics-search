"""The optional provider task ``casp_gen`` (ADR-0024 D-6, D-13): tiers, matrix, absent row."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.providers.factory import build_providers
from robosearch.settings import (
    CASP_TASKS,
    OPTIONAL_TASK_NAMES,
    PROVIDER_TASKS,
    REQUIRED_TASK_NAMES,
    TASK_NAMES,
    ProvidersConfig,
    ProvidersConfigError,
    Settings,
    Tier,
    load_providers_config,
)

pytestmark = pytest.mark.unit

PINNED_7B: dict[str, Any] = {
    "tier": "local",
    "provider": "mlx_local",
    "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "revision": "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
    "extra": {"max_new_tokens": 1024},
}


def _raw(**extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        name: {"tier": "mock", "provider": "mock"} for name in REQUIRED_TASK_NAMES
    }
    raw["text_embed"]["dims"] = 1024
    raw["video_embed"]["dims"] = 512
    raw["ts_embed"]["dims"] = 256
    raw.update(extra)
    return raw


def test_casp_gen_is_an_optional_task() -> None:
    assert CASP_TASKS == ("casp_gen",)
    assert "casp_gen" in OPTIONAL_TASK_NAMES
    assert "casp_gen" in TASK_NAMES
    assert "casp_gen" not in REQUIRED_TASK_NAMES
    assert PROVIDER_TASKS["mock"] == set(TASK_NAMES)
    assert "casp_gen" in PROVIDER_TASKS["mlx_local"]
    for provider in ("hf_local", "ollama", "openai_api", "gemini_api"):
        assert "casp_gen" not in PROVIDER_TASKS[provider], provider


def test_row_may_be_absent_and_the_mock_tier_loads() -> None:
    absent = ProvidersConfig.model_validate(_raw())
    assert absent.casp_gen is None
    assert "casp_gen" not in absent.tasks()
    with pytest.raises(KeyError, match="not configured"):
        absent.get("casp_gen")
    mock = ProvidersConfig.model_validate(_raw(casp_gen={"tier": "mock", "provider": "mock"}))
    assert mock.get("casp_gen").tier is Tier.MOCK
    assert tuple(mock.tasks())[-1] == "casp_gen"


def test_build_providers_still_works_when_the_row_is_absent() -> None:
    providers = build_providers(ProvidersConfig.model_validate(_raw()))
    assert set(providers) == set(REQUIRED_TASK_NAMES)


def test_local_tier_needs_a_pinned_revision_and_no_budget() -> None:
    local = ProvidersConfig.model_validate(_raw(casp_gen=PINNED_7B))
    assert local.get("casp_gen").manifest_identity()[2] == PINNED_7B["revision"]
    no_pin = {k: v for k, v in PINNED_7B.items() if k != "revision"}
    with pytest.raises(ValidationError, match="pinned revision"):
        ProvidersConfig.model_validate(_raw(casp_gen=no_pin))
    with pytest.raises(ValidationError, match="budget_usd"):
        ProvidersConfig.model_validate(_raw(casp_gen={**PINNED_7B, "budget_usd": 1}))


@pytest.mark.parametrize("provider", ["gemini_api", "openai_api"])
def test_api_tier_is_a_load_error(provider: str) -> None:
    row = {"tier": "api", "provider": provider, "model": "some-model", "budget_usd": 5}
    with pytest.raises(ValidationError, match="casp_gen"):
        ProvidersConfig.model_validate(_raw(casp_gen=row))


@pytest.mark.parametrize("provider", ["hf_local", "ollama"])
def test_other_local_providers_cannot_serve_it(provider: str) -> None:
    row = {**PINNED_7B, "provider": provider}
    with pytest.raises(ValidationError, match="cannot serve this task"):
        ProvidersConfig.model_validate(_raw(casp_gen=row))


def test_loader_accepts_the_row_from_a_yaml_file(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(_raw(casp_gen=PINNED_7B)), encoding="utf-8")
    assert load_providers_config(path).get("casp_gen").provider == "mlx_local"
    path.write_text(json.dumps(_raw(casp_gen={**PINNED_7B, "typo": 1})), encoding="utf-8")
    with pytest.raises(ProvidersConfigError):
        load_providers_config(path)


def test_the_api_guard_still_knows_the_task() -> None:
    settings = Settings(_env_file=None, allow_api=False)  # pyright: ignore[reportCallIssue]
    with pytest.raises(Exception, match="api"):
        settings.require_api_allowed("casp_gen")
