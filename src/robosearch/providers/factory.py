"""Provider factory: ``(tier, provider)`` + task -> a concrete provider (CLAUDE.md 4.5, inv. 11).

``build_provider`` is the single place that turns a ``configs/providers.yaml`` row into an object.
It builds ``mock`` and the three local providers; the ``api`` tier is NOT built here (those
providers are reached only through the budgeted API guard of section 2.2) and raises
``ProviderUnavailableError``. Heavy libraries are imported lazily by the providers themselves, so
importing this module and building a provider is cheap until the first model call.
"""

from __future__ import annotations

from robosearch.providers.base import Provider, UsageSink
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.providers.mlx_local import MlxGenerator, MlxTextEmbedder
from robosearch.providers.mock import build_mock_provider
from robosearch.providers.ollama import OllamaGenerator
from robosearch.providers.ts_summary import SUMMARY_TS_MODEL_ID, SummaryTSEmbedder
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import (
    PROVIDER_TASKS,
    DeviceChoice,
    ProvidersConfig,
    ProviderTaskConfig,
    Tier,
    get_settings,
)

__all__ = ["build_provider", "build_providers"]

_GENERATIVE_TASKS = frozenset({"captioner", "router_llm", "router_llm_fallback", "judge"})


def build_provider(
    task: str,
    cfg: ProviderTaskConfig,
    *,
    usage_sink: UsageSink | None = None,
    device: DeviceChoice | None = None,
) -> Provider:
    """Build the provider of ``task`` from its config row.

    ``device`` (hf_local only) defaults to ``Settings.device``. ``usage_sink`` is accepted for the
    API tier's sake and is unused here: local and mock providers never spend money.
    """
    del usage_sink
    if cfg.tier is Tier.API:
        raise ProviderUnavailableError(
            f"{task}: api tier provider {cfg.provider!r} is not built by the provider factory; "
            "paid providers are reachable only through the budgeted API guard "
            "(CLAUDE.md 2.2, ROBOSEARCH_ALLOW_API)"
        )
    if cfg.tier is Tier.MOCK:
        return build_mock_provider(task, cfg)
    served = PROVIDER_TASKS.get(cfg.provider, frozenset())
    if task not in served:
        raise ValueError(f"provider {cfg.provider!r} cannot serve task {task!r}")
    if cfg.provider == "hf_local":
        choice = device if device is not None else get_settings().device
        if task == "text_embed":
            return HfTextEmbedder(cfg, task=task, device=choice)
        if task == "video_embed":
            return HfImageTextEmbedder(cfg, task=task, device=choice)
        if task == "ts_embed":
            if cfg.model != SUMMARY_TS_MODEL_ID:
                raise ProviderUnavailableError(
                    f"ts_embed on hf_local supports only the weight-free model "
                    f"{SUMMARY_TS_MODEL_ID!r} (D-022), got {cfg.model!r}; use the mock tier "
                    "for other ids"
                )
            return SummaryTSEmbedder(cfg, task=task)
        return HfGenerator(cfg, task=task, device=choice)
    if cfg.provider == "mlx_local":
        if task == "text_embed":
            return MlxTextEmbedder(cfg, task=task)
        return MlxGenerator(cfg, task=task)
    if cfg.provider == "ollama":
        return OllamaGenerator(cfg, task=task)
    raise ValueError(f"unknown local provider {cfg.provider!r}")  # pragma: no cover


def build_providers(
    providers_config: ProvidersConfig,
    *,
    usage_sink: UsageSink | None = None,
    device: DeviceChoice | None = None,
) -> dict[str, Provider]:
    """Build every configured task (see :func:`build_provider`); closes nothing on failure."""
    return {
        name: build_provider(name, cfg, usage_sink=usage_sink, device=device)
        for name, cfg in providers_config.tasks().items()
    }
