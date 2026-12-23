"""Provider factory: ``(tier, provider)`` + task -> a concrete provider (CLAUDE.md 4.5, inv. 11).

``build_provider`` is the single place that turns a ``configs/providers.yaml`` row into an object.
It builds ``mock`` and the three local providers; the ``api`` tier is NOT built here (those
providers are reached only through the budgeted API guard of section 2.2) and raises
``ProviderUnavailableError``. Heavy libraries are imported lazily by the providers themselves, so
importing this module and building a provider is cheap until the first model call.
"""

from __future__ import annotations

from collections.abc import Mapping

from robosearch.providers.base import Provider, UsageSink
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.providers.local_er import LocalEmbodiedReasoner
from robosearch.providers.mlx_local import MlxGenerator, MlxPolicyGenerator, MlxTextEmbedder
from robosearch.providers.mock import build_mock_provider
from robosearch.providers.mock_er import MockERAgent, NoiseSpec, provider_error_class_extra
from robosearch.providers.ollama import OllamaGenerator
from robosearch.providers.ts_summary import SUMMARY_TS_MODEL_ID, SummaryTSEmbedder
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import (
    ER_API_TASKS,
    PROVIDER_TASKS,
    DeviceChoice,
    ProvidersConfig,
    ProviderTaskConfig,
    Tier,
    get_settings,
)

__all__ = ["build_provider", "build_providers", "er_api_task_config"]

_GENERATIVE_TASKS = frozenset({"captioner", "router_llm", "router_llm_fallback", "judge"})


def _int_extra(extra: Mapping[str, object], key: str, default: int) -> int:
    value = extra.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"extra.{key} must be an integer, got {value!r}")
    return value


def _build_mock_er_agent(task: str, cfg: ProviderTaskConfig) -> MockERAgent:
    """The mock ``er_agent``: an ``ERAgentReasoner`` (scripted policy) that is also an
    ``EmbodiedReasoner``. Optional ``extra`` keys: ``seed``, ``noise`` (as the other ER mocks),
    ``max_attempts`` (1 to 3, default 2), ``search_calls`` (0 to 6, default 2),
    ``strict_signatures`` (bool), ``invalid_call_every`` (int >= 0, default 0),
    ``provider_error_every`` (int >= 0, default 0) and ``provider_error_class`` (an
    ``ERErrorClass`` value, default ``incomplete``)."""
    extra = cfg.extra
    raw_noise = extra.get("noise")
    if raw_noise is not None and not isinstance(raw_noise, Mapping):
        raise ValueError(f"extra.noise must be a mapping of NoiseSpec fields, got {raw_noise!r}")
    strict = extra.get("strict_signatures", False)
    if not isinstance(strict, bool):
        raise ValueError(f"extra.strict_signatures must be a bool, got {strict!r}")
    return MockERAgent(
        None,
        noise=None if raw_noise is None else NoiseSpec.model_validate(raw_noise),
        seed=_int_extra(extra, "seed", 0),
        task=task,
        max_attempts=_int_extra(extra, "max_attempts", 2),
        search_calls=_int_extra(extra, "search_calls", 2),
        strict_signatures=strict,
        invalid_call_every=_int_extra(extra, "invalid_call_every", 0),
        provider_error_every=_int_extra(extra, "provider_error_every", 0),
        provider_error_class=provider_error_class_extra(extra),
    )


def build_provider(
    task: str,
    cfg: ProviderTaskConfig,
    *,
    usage_sink: UsageSink | None = None,
    device: DeviceChoice | None = None,
) -> Provider:
    """Build the provider of ``task`` from its config row.

    ``device`` (hf_local only) defaults to ``Settings.device``. ``usage_sink`` is accepted for the
    API tier's sake and is unused here: local and mock providers never spend money. The ``mock``
    tier of ``er_agent`` builds a ``MockERAgent`` (an ``ERAgentReasoner``); its ``api`` tier is
    never built here (the ER stages construct it behind the guard).
    """
    del usage_sink
    if cfg.tier is Tier.API:
        raise ProviderUnavailableError(
            f"{task}: api tier provider {cfg.provider!r} is not built by the provider factory; "
            "paid providers are reachable only through the budgeted API guard "
            "(CLAUDE.md 2.2, ROBOSEARCH_ALLOW_API)"
        )
    if cfg.tier is Tier.MOCK:
        if task == "er_agent":  # the only mock that is also an ERAgentReasoner (agent_turn)
            return _build_mock_er_agent(task, cfg)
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
        if task == "er_baseline":
            return LocalEmbodiedReasoner(cfg, task=task)
        if task == "text_embed":
            return MlxTextEmbedder(cfg, task=task)
        if task == "casp_gen":
            return MlxPolicyGenerator(cfg, task=task)
        return MlxGenerator(cfg, task=task)
    if cfg.provider == "ollama":
        return OllamaGenerator(cfg, task=task)
    raise ValueError(f"unknown local provider {cfg.provider!r}")  # pragma: no cover


def er_api_task_config(providers_config: ProvidersConfig, task: str) -> ProviderTaskConfig | None:
    """The ``api`` row of an ER task (model id, budget), or ``None`` if it is absent or not ``api``.

    The ER stages build their provider themselves through ``providers.gemini_robotics`` behind the
    budgeted API guard; this only reads the configured row (no key, no network, no import).
    """
    if task not in ER_API_TASKS:
        raise ValueError(f"{task!r} is not an ER api task; known: {', '.join(ER_API_TASKS)}")
    row: ProviderTaskConfig | None = getattr(providers_config, task)
    return row if row is not None and row.tier is Tier.API else None


def build_providers(
    providers_config: ProvidersConfig,
    *,
    usage_sink: UsageSink | None = None,
    device: DeviceChoice | None = None,
) -> dict[str, Provider]:
    """Build every configured task (see :func:`build_provider`); closes nothing on failure.

    ``api`` rows of the five ER tasks (``ER_API_TASKS``) are skipped, not built and not refused:
    the ER stages construct them behind the API guard (see :func:`er_api_task_config`), and the
    result never contains them. Every other ``api`` row is still refused.
    """
    return {
        name: build_provider(name, cfg, usage_sink=usage_sink, device=device)
        for name, cfg in providers_config.tasks().items()
        if not (name in ER_API_TASKS and cfg.tier is Tier.API)
    }
