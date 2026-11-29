"""Provider factory: every locally permitted (provider, task) pair builds; api tier is refused."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from robosearch.providers import factory
from robosearch.providers.base import (
    Captioner,
    ImageTextEmbedder,
    Judge,
    Provider,
    StructuredLLM,
    TextEmbedder,
)
from robosearch.providers.factory import build_provider, build_providers
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.providers.mlx_local import MlxGenerator, MlxTextEmbedder
from robosearch.providers.mock import MockTextEmbedder
from robosearch.providers.ollama import OllamaGenerator
from robosearch.schemas.errors import ApiNotAllowedError, ProviderUnavailableError
from robosearch.settings import (
    PROVIDER_TASKS,
    DeviceChoice,
    ProviderTaskConfig,
    Tier,
    load_providers_config,
)
from tests.unit.providers.local_support import SHA, local_cfg

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
LLM_TASKS = ("captioner", "router_llm", "router_llm_fallback", "judge")

needs_darwin = pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only")


def _cfg(provider: str, task: str) -> ProviderTaskConfig:
    pin = SHA if provider in ("hf_local", "mlx_local") else None
    dims = 16 if task in ("text_embed", "video_embed", "ts_embed") else None
    return local_cfg(provider, "org/model", revision=pin, dims=dims)


@pytest.mark.parametrize("task", ["text_embed", "video_embed", "ts_embed", *LLM_TASKS])
@pytest.mark.parametrize("provider", ["hf_local", "mlx_local", "ollama"])
def test_every_permitted_local_pair_builds_or_is_explicitly_unimplemented(
    provider: str, task: str
) -> None:
    cfg = _cfg(provider, task)
    if task not in PROVIDER_TASKS[provider]:
        with pytest.raises(ValueError, match="cannot serve"):
            build_provider(task, cfg)
        return
    if provider == "mlx_local" and sys.platform != "darwin":
        pytest.skip("mlx_local is darwin only")
    if (provider, task) == ("hf_local", "ts_embed"):
        with pytest.raises(ProviderUnavailableError, match="robosearch-ts-summary"):
            build_provider(task, cfg)
        return
    built = build_provider(task, cfg)
    try:
        assert isinstance(built, Provider)
        assert built.info.provider == provider and built.info.task == task
        assert built.info.tier is Tier.LOCAL and built.info.model == "org/model"
        expected: dict[tuple[str, str], type] = {
            ("hf_local", "text_embed"): HfTextEmbedder,
            ("hf_local", "video_embed"): HfImageTextEmbedder,
            ("mlx_local", "text_embed"): MlxTextEmbedder,
        }
        default = {"hf_local": HfGenerator, "mlx_local": MlxGenerator, "ollama": OllamaGenerator}
        assert type(built) is expected.get((provider, task), default[provider])
        if task in LLM_TASKS:
            assert isinstance(built, Captioner | StructuredLLM | Judge)
        if task == "text_embed":
            assert isinstance(built, TextEmbedder)
        if task == "video_embed":
            assert isinstance(built, ImageTextEmbedder)
    finally:
        built.close()


def test_hf_local_ts_embed_builds_the_summary_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.providers import ts_summary
    from tests.unit.providers.test_ts_summary import synthetic_artifact

    art = synthetic_artifact()
    art.write(tmp_path / "ts.json")
    monkeypatch.setattr(ts_summary, "default_artifact_roots", lambda: (tmp_path,))
    cfg = local_cfg(
        "hf_local",
        "robosearch-ts-summary",
        revision=art.revision,
        dims=80,
        extra={"artifact": "ts.json"},
    )
    built = build_provider("ts_embed", cfg)
    try:
        assert type(built) is ts_summary.SummaryTSEmbedder
        assert built.info.model == "robosearch-ts-summary" and built.info.task == "ts_embed"
        assert built.info.revision == art.revision and built.info.dims == 80
    finally:
        built.close()


def test_building_does_not_load_a_model() -> None:
    built = build_provider("text_embed", _cfg("hf_local", "text_embed"))
    assert isinstance(built, HfTextEmbedder) and built.device is None
    built.close()


def test_mock_tier_is_built_by_the_mock_factory() -> None:
    cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=12)
    built = build_provider("text_embed", cfg)
    assert isinstance(built, MockTextEmbedder) and built.info.dims == 12


@pytest.mark.parametrize("provider", ["openai_api", "gemini_api"])
def test_api_tier_is_refused_with_a_clear_error(provider: str) -> None:
    cfg = ProviderTaskConfig(tier=Tier.API, provider=provider, model="m", budget_usd=1.0)
    with pytest.raises(ProviderUnavailableError, match="API guard") as err:
        build_provider("judge", cfg)
    assert not isinstance(err.value, ApiNotAllowedError)


def test_usage_sink_is_accepted_and_unused_for_local_providers() -> None:
    class Sink:
        def check(self, task: str, estimated_cost_usd: float) -> None:
            raise AssertionError("local providers never call the sink")

        def record(self, usage: object, *, task: str) -> None:
            raise AssertionError("local providers never call the sink")

    built = build_provider("router_llm", _cfg("ollama", "router_llm"), usage_sink=Sink())  # type: ignore[arg-type]
    assert isinstance(built, OllamaGenerator)
    built.close()


def test_device_defaults_to_settings_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[DeviceChoice] = []

    class Spy(HfTextEmbedder):
        def __init__(self, cfg: ProviderTaskConfig, *, task: str, device: DeviceChoice) -> None:
            captured.append(device)
            super().__init__(cfg, task=task, device=device)

    monkeypatch.setattr(factory, "HfTextEmbedder", Spy)
    monkeypatch.setenv("ROBOSEARCH_DEVICE", "cpu")
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    cfg = _cfg("hf_local", "text_embed")
    build_provider("text_embed", cfg).close()
    build_provider("text_embed", cfg, device=DeviceChoice.MPS).close()
    assert captured == [DeviceChoice.CPU, DeviceChoice.MPS]


@needs_darwin
def test_build_providers_from_the_committed_config_is_lazy_and_pinned() -> None:
    """Pins: local models (built lazily); mock router; local 7B judge (Phase 3, Q-6)."""
    config = load_providers_config(ROOT / "configs" / "providers.yaml")
    built = build_providers(config)
    try:
        assert set(built) == set(config.tasks())
        for name in ("text_embed", "video_embed", "ts_embed", "captioner", "judge"):
            assert built[name].info.tier is Tier.LOCAL, name
        assert built["router_llm"].info.tier is Tier.MOCK
        assert built["ts_embed"].info.dims == 80  # the weight-free embedder is real, not lazy
        assert built["ts_embed"].info.revision == config.ts_embed.revision
    finally:
        for provider in built.values():
            provider.close()


@needs_darwin
def test_build_providers_mixed_local_config_is_lazy(tmp_path: Path) -> None:
    text = """
text_embed: {tier: local, provider: hf_local, model: org/e5, revision: @SHA@, dims: 384}
video_embed: {tier: local, provider: hf_local, model: org/siglip, revision: @SHA@, dims: 768}
ts_embed: {tier: mock, provider: mock, dims: 256}
captioner: {tier: local, provider: mlx_local, model: org/vlm, revision: @SHA@}
router_llm: {tier: local, provider: ollama, model: "qwen2.5:3b"}
judge: {tier: local, provider: hf_local, model: org/judge, revision: @SHA@}
router_llm_fallback: {tier: api, provider: gemini_api, model: m, budget_usd: 1}
""".replace("@SHA@", SHA)
    path = tmp_path / "providers.yaml"
    path.write_text(text)
    config = load_providers_config(path)
    with pytest.raises(ProviderUnavailableError, match="API guard"):
        build_providers(config)
    without_api = config.model_copy(update={"router_llm_fallback": None})
    built = build_providers(without_api)
    try:
        assert {n: type(p).__name__ for n, p in built.items()} == {
            "text_embed": "HfTextEmbedder",
            "video_embed": "HfImageTextEmbedder",
            "ts_embed": "MockTSEmbedder",
            "captioner": "MlxGenerator",
            "router_llm": "OllamaGenerator",
            "judge": "HfGenerator",
        }
        assert built["text_embed"].info.dims == 384  # configured dims: no model load needed
    finally:
        for provider in built.values():
            provider.close()
