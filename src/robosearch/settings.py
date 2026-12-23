"""Runtime settings and provider configuration (CLAUDE.md sections 2.1-2.4, 4.5, 10.5-10.6).

Layering (decision D-014): this module sits directly above ``robosearch.schemas`` and imports
nothing else internal. Importing it has no side effects beyond one ``is_file`` probe for the
``.env`` location: no ``Settings()`` instance is created, no directory is made, no subprocess
is run and nothing touches the network. Directories are created only by
:meth:`Settings.ensure_dirs`.

Environment variables (prefix ``ROBOSEARCH_``): ``DATA_DIR``, ``SHARED_DATA_DIR``, ``WORKERS``,
``DEVICE``, ``ALLOW_API``, ``API_BUDGET_USD``, ``PROVIDERS_CONFIG_PATH``, ``HEAVY_LOCK`` (the
machine-wide lock file, default ``${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock``, never under
``DATA_DIR``). Empty values behave as unset. API keys are *not* prefixed (``OPENAI_API_KEY``,
``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``);
they come from the environment or the gitignored ``<repo>/.env`` and never appear in ``repr``,
dumps or logs (CLAUDE.md section 2.2, rule 5).

Optional scale-out services (Phase 5; none is needed or contacted by the default local setup):
``LAKE_URI`` (``file://`` or ``s3://`` lake root; unset = ``<data_dir>/lake``),
``S3_ENDPOINT_URL``, ``S3_REGION``, ``S3_ACCESS_KEY_ID``, ``S3_SECRET_ACCESS_KEY`` (both or
neither; neither = anonymous), ``VESPA_URL``, ``VESPA_CONFIG_URL``, ``CLICKHOUSE_URL``,
``CLICKHOUSE_DATABASE``, ``CLICKHOUSE_USER``, ``CLICKHOUSE_PASSWORD``, ``LOG_SINK``
(``none`` | ``clickhouse``) and ``ALLOW_REMOTE_SERVICES``. Service URLs must be loopback unless
``ALLOW_REMOTE_SERVICES=1`` and must not carry credentials. The S3 client is always configured
explicitly from these values, so the AWS credential chain (``~/.aws``, ``AWS_*``) is never used.
Endpoints and credentials are read from the environment only: never persist or log them.

``.env`` location: ``ROBOSEARCH_ENV_FILE`` (if set, even empty) overrides the path; empty means
no env file. Otherwise ``<repo>/.env`` is used when it exists, probed at ``Settings``
construction. ``Settings(_env_file=None)`` also disables it.

Spawned workers (CLAUDE.md section 2.3 uses ``spawn``) do not share this process's cached
settings. ``override_settings`` therefore also exports the overridden non-secret fields as
``ROBOSEARCH_*`` environment variables, which a spawned child inherits and reads on its first
``get_settings()``. For explicit control pass ``initializer=install_settings,
initargs=(get_settings(),)`` to the executor. API keys are never exported: workers read them from
the environment / ``.env`` themselves (or receive them through ``install_settings``).

Error handling for callers: ``ApiNotAllowedError`` is a *policy refusal*, not a transient
failure. It is NOT retryable; catch it before its base ``ProviderUnavailableError`` so retry or
fallback logic for unavailable backends does not swallow it.
"""

from __future__ import annotations

import ipaddress
import os
import re
import subprocess
import sys
from collections.abc import Generator, Hashable, Iterator, Mapping
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final, Self, cast
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from robosearch.schemas.errors import ApiNotAllowedError
from robosearch.schemas.index import VECTOR_FIELD_TO_TASK
from robosearch.schemas.uri import is_local, uri_from_local_path, validate_storage_uri

__all__ = [
    "CASP_TASKS",
    "ER_API_TASKS",
    "ER_LOCAL_TASKS",
    "OPTIONAL_TASK_NAMES",
    "PROVIDERS_BY_TIER",
    "PROVIDER_TASKS",
    "REQUIRED_TASK_NAMES",
    "TASK_NAMES",
    "ApiNotAllowedError",
    "DeviceChoice",
    "LogSinkKind",
    "ProviderTaskConfig",
    "ProvidersConfig",
    "ProvidersConfigError",
    "ServiceConfigError",
    "Settings",
    "Tier",
    "clear_settings_cache",
    "get_settings",
    "install_settings",
    "load_providers_config",
    "override_settings",
    "settings_override",
]


class Tier(StrEnum):
    """Compute tier of a provider (CLAUDE.md section 2.2)."""

    MOCK = "mock"
    LOCAL = "local"
    API = "api"


class DeviceChoice(StrEnum):
    """ML device preference; ``auto`` lets the provider pick (MPS > CUDA > CPU)."""

    AUTO = "auto"
    MPS = "mps"
    CUDA = "cuda"
    CPU = "cpu"


class ProvidersConfigError(ValueError):
    """Raised when ``configs/providers.yaml`` is missing, unparsable or invalid."""


class LogSinkKind(StrEnum):
    """Optional mirror of the local serving logs (ADR-0016)."""

    NONE = "none"
    CLICKHOUSE = "clickhouse"


class ServiceConfigError(ValueError):
    """An optional service is not configured well enough to be used. Holds no secret."""


_DATABASE_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
_SERVICE_URL_FIELDS: Final[tuple[str, ...]] = (
    "s3_endpoint_url",
    "vespa_url",
    "vespa_config_url",
    "clickhouse_url",
)


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _service_url(value: str) -> str:
    """``http(s)://host[:port]`` without credentials, path, query or fragment.

    Error messages never repeat the value (it may hold a pasted credential).
    """
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises ValueError for a malformed port
    except ValueError:
        raise ValueError("service URL is malformed") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("service URL must be http(s)://host[:port]")
    if parts.username is not None or parts.password is not None:
        raise ValueError("service URL must not contain credentials; use the credential variables")
    if parts.path not in ("", "/") or parts.query or parts.fragment or "?" in value or "#" in value:
        raise ValueError("service URL must not contain a path, query or fragment")
    if any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError("service URL must not contain whitespace or control characters")
    return f"{parts.scheme}://{parts.netloc}"


# --------------------------------------------------------------------------- task catalogue
REQUIRED_TASK_NAMES: Final[tuple[str, ...]] = (
    "text_embed",
    "video_embed",
    "ts_embed",
    "captioner",
    "router_llm",
    "judge",
)
ER_API_TASKS: Final[tuple[str, ...]] = (
    "er_bench",
    "er_judge",
    "er_annotate",
    "media_query",
    "er_agent",
)
"""Embodied-reasoning tasks (ADR-0023 D-6) that may use the ``api`` tier, only through
``gemini_api`` and only with a ``budget_usd``. ``er_agent`` stays unconfigured until the second
go (ADR-0023 D-12). They are separate tasks because ``configs/providers.yaml`` has one row per
task name and the local ``judge`` row must stay."""

ER_LOCAL_TASKS: Final[tuple[str, ...]] = ("er_baseline",)
"""The local baseline of ER-Sim-Bench: ``mlx_local``, pinned revision, never api, no budget."""

CASP_TASKS: Final[tuple[str, ...]] = ("casp_gen",)
"""Code as Search Policies (ADR-0024 D-6): ``casp_gen`` writes policy programs. Tiers ``mock`` and
``local`` only (``mlx_local`` with a pinned revision, no budget); the ``api`` tier is a load error
in this iteration (ADR-0024 D-13: no API arm)."""

OPTIONAL_TASK_NAMES: Final[tuple[str, ...]] = (
    "router_llm_fallback",
    *ER_API_TASKS,
    *ER_LOCAL_TASKS,
    *CASP_TASKS,
)
TASK_NAMES: Final[tuple[str, ...]] = REQUIRED_TASK_NAMES + OPTIONAL_TASK_NAMES

# Tasks whose output is stored in the index; derived from the schema contract so the two
# cannot drift. Never allowed on the api tier (invariant 11); local needs a pinned revision
# (invariant 12); mock needs dims.
_INDEX_EMBED_TASKS: Final[frozenset[str]] = frozenset(VECTOR_FIELD_TO_TASK.values())

PROVIDERS_BY_TIER: Final[Mapping[Tier, frozenset[str]]] = {
    Tier.MOCK: frozenset({"mock"}),
    Tier.LOCAL: frozenset({"hf_local", "mlx_local", "ollama"}),
    Tier.API: frozenset({"openai_api", "gemini_api"}),
}
"""Providers allowed per tier. A provider outside its tier's set is rejected, so a config
cannot smuggle an API provider in under ``tier: local`` and bypass the API guard."""

_EMBED_TASKS_ALL = frozenset({"text_embed", "video_embed", "ts_embed"})
_LLM_TASKS = frozenset({"captioner", "judge", "router_llm", "router_llm_fallback"})

PROVIDER_TASKS: Final[Mapping[str, frozenset[str]]] = {
    "mock": frozenset(TASK_NAMES),
    "hf_local": _EMBED_TASKS_ALL | _LLM_TASKS,
    "mlx_local": _LLM_TASKS | {"text_embed"} | frozenset(ER_LOCAL_TASKS) | frozenset(CASP_TASKS),
    "ollama": _LLM_TASKS,
    "openai_api": frozenset({"captioner", "judge", "router_llm_fallback"}),
    "gemini_api": frozenset({"captioner", "judge", "router_llm_fallback", *ER_API_TASKS}),
}
"""Capability matrix: which tasks each provider can serve (a config naming e.g.
``video_embed: ollama`` is rejected)."""

_SHA_PINNED_PROVIDERS: Final[frozenset[str]] = frozenset({"hf_local", "mlx_local"})
_SHA_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{7,40}")

_ALL_PROVIDERS: Final[tuple[str, ...]] = tuple(sorted(PROVIDER_TASKS))

_API_KEY_PROVIDERS: Final[Mapping[str, str]] = {
    "openai_api": "openai_api_key",
    "gemini_api": "gemini_api_key",
}


# --------------------------------------------------------------------------- locations
_PROVIDERS_RELATIVE: Final[Path] = Path("configs/providers.yaml")


def _find_repo_root() -> Path | None:
    """First ancestor of this file holding both ``pyproject.toml`` and ``configs/providers.yaml``.

    Returns ``None`` when not running from a source checkout (e.g. installed package).
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / _PROVIDERS_RELATIVE).is_file():
            return parent
    return None


def _default_data_dir() -> Path:
    """``<repo root>/data``; falls back to the cwd-relative ``./data`` outside a checkout."""
    root = _find_repo_root()
    return Path("data") if root is None else root / "data"


def _default_heavy_lock_path() -> Path:
    """Machine-wide heavy-job lock: ``${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock``.

    Deliberately NOT under ``data_dir``: CLAUDE.md 10.6 allows one heavy job per machine while
    worktrees each use their own data dir. A relative ``XDG_CACHE_HOME`` is ignored (XDG spec).
    Evaluated at ``Settings`` construction; no disk access.
    """
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path("~/.cache").expanduser()
    return base / "robosearch" / "heavy.lock"


def _default_providers_path() -> Path:
    """Repo-root ``configs/providers.yaml``; falls back to the cwd-relative path."""
    root = _find_repo_root()
    return _PROVIDERS_RELATIVE if root is None else root / _PROVIDERS_RELATIVE


def _resolve_env_file() -> Path | None:
    """Path of the dotenv file to read, evaluated at ``Settings`` construction.

    ``ROBOSEARCH_ENV_FILE`` (set, even empty) wins: empty means no env file. Otherwise
    ``<repo root>/.env`` if it exists.
    """
    override = os.environ.get("ROBOSEARCH_ENV_FILE")
    if override is not None:
        return Path(override).expanduser() if override.strip() else None
    root = _find_repo_root()
    candidate = None if root is None else root / ".env"
    return candidate if candidate is not None and candidate.is_file() else None


# --------------------------------------------------------------------------- worker count
def _parse_cpuinfo_physical(text: str) -> int | None:
    """Count unique (physical id, core id) pairs in Linux ``/proc/cpuinfo`` text."""
    cores: set[tuple[str, str]] = set()
    physical, core = "0", None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "physical id":
            physical = value
        elif key == "core id":
            core = value
        elif not key and core is not None:  # blank line ends a processor block
            cores.add((physical, core))
            physical, core = "0", None
    if core is not None:
        cores.add((physical, core))
    return len(cores) or None


def _read_cpuinfo() -> str:
    return Path("/proc/cpuinfo").read_text(encoding="utf-8")


def _physical_cores() -> int:
    """Physical core count, best effort. Called lazily (at ``Settings`` construction only).

    darwin: ``sysctl -n hw.physicalcpu`` (short timeout). Linux: unique cores in
    ``/proc/cpuinfo`` (so SMT is detected, not assumed). Any failure falls back to
    ``os.cpu_count()`` (logical cores), which only over-estimates; ``ROBOSEARCH_WORKERS`` wins.
    """
    logical = os.cpu_count() or 1
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
            ).stdout
            count = int(out.strip())
        elif sys.platform.startswith("linux"):
            parsed = _parse_cpuinfo_physical(_read_cpuinfo())
            count = logical if parsed is None else parsed
        else:
            count = logical
    except (OSError, subprocess.SubprocessError, ValueError):
        return logical
    return count if count >= 1 else logical


def _default_workers() -> int:
    """``max(1, physical cores - 2)`` (CLAUDE.md section 2.3)."""
    return max(1, _physical_cores() - 2)


# --------------------------------------------------------------------------- Settings
class Settings(BaseSettings):
    """Process-wide settings, read from ``ROBOSEARCH_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ROBOSEARCH_",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,  # a rejected URL or credential is never echoed
    )

    data_dir: Path = Field(default_factory=_default_data_dir)
    shared_data_dir: Path | None = None
    workers: int = Field(default_factory=_default_workers, ge=1)
    device: DeviceChoice = DeviceChoice.AUTO
    allow_api: bool = False
    api_budget_usd: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    providers_config_path: Path = Field(default_factory=_default_providers_path)
    heavy_lock: Path = Field(default_factory=_default_heavy_lock_path)

    # Optional scale-out services (Phase 5, ADR-0014..0018). Unused unless selected.
    lake_uri: str | None = None
    allow_remote_services: bool = False
    s3_endpoint_url: str | None = None
    s3_region: str = Field(default="us-east-1", min_length=1)
    vespa_url: str = "http://127.0.0.1:8080"
    vespa_config_url: str = "http://127.0.0.1:19071"
    clickhouse_url: str = "http://127.0.0.1:8123"
    clickhouse_database: str = "robosearch"
    clickhouse_user: str | None = None
    log_sink: LogSinkKind = LogSinkKind.NONE

    # Secrets: not ROBOSEARCH_-prefixed, never in repr or dumps. Because of the validation
    # aliases, init kwargs use the alias too: ``Settings(OPENAI_API_KEY=...)``.
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY"),
        repr=False,
        exclude=True,
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        repr=False,
        exclude=True,
    )
    s3_access_key_id: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ROBOSEARCH_S3_ACCESS_KEY_ID"),
        repr=False,
        exclude=True,
    )
    s3_secret_access_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ROBOSEARCH_S3_SECRET_ACCESS_KEY"),
        repr=False,
        exclude=True,
    )
    clickhouse_password: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ROBOSEARCH_CLICKHOUSE_PASSWORD"),
        repr=False,
        exclude=True,
    )

    def __init__(self, **values: Any) -> None:
        # Resolve the .env location lazily (not at import); an explicit `_env_file` still wins.
        if "_env_file" not in values:
            values["_env_file"] = _resolve_env_file()
        super().__init__(**values)

    # ------------------------------------------------------------------ validators
    @field_validator("data_dir", "providers_config_path", "heavy_lock")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("shared_data_dir")
    @classmethod
    def _resolve_shared_dir(cls, value: Path | None) -> Path | None:
        return None if value is None else value.expanduser().resolve()

    @field_validator(*_SERVICE_URL_FIELDS)
    @classmethod
    def _check_service_url(cls, value: str | None) -> str | None:
        return None if value is None else _service_url(value)

    @field_validator("lake_uri")
    @classmethod
    def _check_lake_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            validate_storage_uri(value)
        except ValueError:
            # The URI validator quotes its input, which may carry userinfo or a signed query.
            raise ValueError(
                "lake_uri is not a valid storage URI (file:///abs/path or s3://bucket/prefix; "
                "no credentials, query, fragment or spaces)"
            ) from None
        if not (is_local(value) or value.startswith("s3://")):
            raise ValueError("lake_uri must be a file:// or s3:// URI")
        return value

    @field_validator("clickhouse_database")
    @classmethod
    def _check_database(cls, value: str) -> str:
        if not _DATABASE_RE.fullmatch(value):
            raise ValueError("clickhouse_database must be a plain identifier")
        return value

    @model_validator(mode="after")
    def _check_services(self) -> Self:
        if not self.allow_remote_services:
            for name in _SERVICE_URL_FIELDS:
                url: str | None = getattr(self, name)
                if url is not None and not _is_loopback_host(urlsplit(url).hostname or ""):
                    raise ValueError(
                        f"{name} is not a loopback address; set "
                        "ROBOSEARCH_ALLOW_REMOTE_SERVICES=1 to send data to another host"
                    )
        if (self.s3_access_key_id is None) != (self.s3_secret_access_key is None):
            raise ValueError("set both S3 credential variables or neither (anonymous access)")
        if (
            self.lake_uri is not None
            and self.lake_uri.startswith("s3://")
            and self.s3_endpoint_url is None
        ):
            raise ValueError("an s3:// lake_uri requires ROBOSEARCH_S3_ENDPOINT_URL")
        return self

    # ------------------------------------------------------------------ API guard
    def require_api_allowed(self, task: str) -> None:
        """Raise :class:`ApiNotAllowedError` unless ``task`` may use the api tier now.

        Index-embedding tasks are refused regardless of the flag (invariant 11); every other
        task needs ``allow_api`` (``ROBOSEARCH_ALLOW_API=1`` or ``--allow-api``). The error is a
        policy refusal and must not be retried (catch it before ``ProviderUnavailableError``).
        """
        if task not in TASK_NAMES:
            raise ValueError(f"unknown provider task {task!r}; known: {', '.join(TASK_NAMES)}")
        if task in _INDEX_EMBED_TASKS:
            raise ApiNotAllowedError(
                f"{task}: index embeddings must never come from an API "
                "(CLAUDE.md invariant 11); use the mock or local tier"
            )
        if not self.allow_api:
            raise ApiNotAllowedError(
                f"The 'api' tier is disabled (task {task!r}). Set ROBOSEARCH_ALLOW_API=1 "
                "(or pass --allow-api) to opt in; usage is capped by "
                f"ROBOSEARCH_API_BUDGET_USD (currently {self.api_budget_usd})."
            )

    def effective_tier(self, task: str, requested: Tier) -> Tier:
        """Return ``requested``, refusing ``api`` via :meth:`require_api_allowed`."""
        if requested is Tier.API:
            self.require_api_allowed(task)
        return requested

    def has_api_key(self, provider: str) -> bool:
        """Whether a non-empty key is configured for ``provider`` (never exposes it).

        Providers without keys (mock, local) return ``False``; an unknown provider name raises
        ``ValueError`` so typos cannot silently look like "no key".
        """
        if provider not in _ALL_PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; known: {', '.join(_ALL_PROVIDERS)}")
        attr = _API_KEY_PROVIDERS.get(provider)
        if attr is None:
            return False
        secret: SecretStr | None = getattr(self, attr)
        return secret is not None and bool(secret.get_secret_value().strip())

    # ------------------------------------------------------------------ derived paths
    @property
    def lake_dir(self) -> Path:
        return self.data_dir / "lake"

    @property
    def catalog_dir(self) -> Path:
        return self.lake_dir / "catalog"

    @property
    def episodes_dir(self) -> Path:
        return self.lake_dir / "episodes"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def search_logs_dir(self) -> Path:
        return self.logs_dir / "search"

    @property
    def feedback_logs_dir(self) -> Path:
        """Root of the feedback log (layout: ``schemas/feedback.py``; ADR-0013 D-2)."""
        return self.logs_dir / "feedback"

    @property
    def labels_dir(self) -> Path:
        return self.data_dir / "labels"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def gate_reports_dir(self) -> Path:
        """Promotion gate: ``<run-id>/report.json`` and the append-only ``ledger.jsonl``
        (ADR-0013 D-8, D-9)."""
        return self.reports_dir / "p4-gate"

    @property
    def locks_dir(self) -> Path:
        return self.data_dir / ".locks"

    @property
    def heavy_lock_path(self) -> Path:
        """The machine-wide heavy-job lock file (``heavy_lock`` / ``ROBOSEARCH_HEAVY_LOCK``).

        Independent of ``data_dir``: default ``${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock``
        so every checkout and worktree contends on the same lock. ``locks_dir`` stays available
        for other, data-dir-scoped locks. ``ensure_dirs`` never creates this path.
        """
        return self.heavy_lock

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / ".cache"

    @property
    def api_cache_dir(self) -> Path:
        return self.cache_dir / "api"

    @property
    def api_ledger_path(self) -> Path:
        return self.cache_dir / "api_ledger.jsonl"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def mlflow_dir(self) -> Path:
        """MLflow file store; tracking URI is ``mlflow_dir.as_uri()`` (``file://...``)."""
        return self.data_dir / "mlruns"

    @property
    def models_dir(self) -> Path:
        """Trained local checkpoints (e.g. the TS encoder, LTR models)."""
        return self.data_dir / "models"

    @property
    def candidate_models_dir(self) -> Path:
        """Retrained candidates, ``<profile>/<version>/``; serving never lists this root
        (ADR-0013 D-6). Masked twins go to the sibling ``models-candidates-masked``."""
        return self.data_dir / "models-candidates"

    def _managed_dirs(self) -> tuple[Path, ...]:
        return (
            self.catalog_dir,
            self.episodes_dir,
            self.index_dir,
            self.search_logs_dir,
            self.feedback_logs_dir,
            self.labels_dir,
            self.reports_dir,
            self.gate_reports_dir,
            self.locks_dir,
            self.api_cache_dir,
            self.runs_dir,
            self.mlflow_dir,
            self.models_dir,
            self.candidate_models_dir,
        )

    def ensure_dirs(self) -> None:
        """Create the data directory tree (idempotent). The only method that touches disk."""
        for path in self._managed_dirs():
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ optional services
    @property
    def lake_root_uri(self) -> str:
        """Root URI of the data lake: ``lake_uri``, else ``file://<data_dir>/lake``.

        ``lake_dir`` remains the *local default* directory and does not follow ``lake_uri``.
        """
        return self.lake_uri if self.lake_uri is not None else uri_from_local_path(self.lake_dir)

    @property
    def dagster_home(self) -> Path:
        """``DAGSTER_HOME`` of the optional orchestrator (created by it, not by
        :meth:`ensure_dirs`)."""
        return self.data_dir / "dagster"

    @property
    def jax_cache_dir(self) -> Path:
        """Persistent XLA compilation cache of the optional MJX backend."""
        return self.cache_dir / "jax"

    def s3_storage_options(self) -> dict[str, object]:
        """Keyword arguments of ``fsspec.filesystem("s3", ...)``. CONTAINS SECRETS: pass it to
        the client only, never log or persist it.

        Anonymous unless both credential variables are set, so the AWS credential chain is never
        consulted; listings are never cached (a cached listing hides objects written by another
        process). Raises :class:`ServiceConfigError` without an endpoint.
        """
        if self.s3_endpoint_url is None:
            raise ServiceConfigError("set ROBOSEARCH_S3_ENDPOINT_URL to use s3:// URIs")
        options: dict[str, object] = {
            "anon": True,
            "client_kwargs": {
                "endpoint_url": self.s3_endpoint_url,
                "region_name": self.s3_region,
            },
            "use_listings_cache": False,
        }
        if self.s3_access_key_id is not None and self.s3_secret_access_key is not None:
            options["anon"] = False
            options["key"] = self.s3_access_key_id.get_secret_value()
            options["secret"] = self.s3_secret_access_key.get_secret_value()
        return options

    def clickhouse_client_options(self) -> dict[str, object]:
        """Keyword arguments of ``clickhouse_connect.get_client``. CONTAINS SECRETS (see
        :meth:`s3_storage_options`). Raises :class:`ServiceConfigError` without a user."""
        if self.clickhouse_user is None:
            raise ServiceConfigError("set ROBOSEARCH_CLICKHOUSE_USER to use ClickHouse")
        parts = urlsplit(self.clickhouse_url)
        secure = parts.scheme == "https"
        password = self.clickhouse_password
        return {
            "host": parts.hostname,
            "port": parts.port if parts.port is not None else (8443 if secure else 8123),
            "secure": secure,
            "database": self.clickhouse_database,
            "username": self.clickhouse_user,
            "password": "" if password is None else password.get_secret_value(),
        }

    def load_providers(self) -> ProvidersConfig:
        """Load ``providers_config_path``."""
        return load_providers_config(self.providers_config_path)


# --------------------------------------------------------------------------- cache / overrides
_installed: Settings | None = None


def get_settings() -> Settings:
    """Process-wide settings, built from the environment on first use and then cached.

    Call :func:`clear_settings_cache` after changing the environment.
    """
    global _installed
    if _installed is None:
        _installed = Settings()
    return _installed


def clear_settings_cache() -> None:
    """Drop the cached instance. Environment variables exported by :func:`override_settings`
    stay in place (only :func:`settings_override` restores them)."""
    global _installed
    _installed = None


def install_settings(settings: Settings) -> None:
    """Install ``settings`` as this process's cached instance (no environment export).

    Intended as a worker initializer: ``ProcessPoolExecutor(mp_context=spawn_ctx,
    initializer=install_settings, initargs=(get_settings(),))``.
    """
    global _installed
    _installed = settings


def _secret_fields() -> dict[str, tuple[str, ...]]:
    """Secret field name -> the env/kwarg aliases it is accepted under."""
    out: dict[str, tuple[str, ...]] = {}
    for name, info in Settings.model_fields.items():
        alias = info.validation_alias
        if isinstance(alias, AliasChoices):
            out[name] = tuple(c for c in alias.choices if isinstance(c, str))
        elif isinstance(alias, str):
            out[name] = (alias,)
    return out


def _exportable_fields() -> tuple[str, ...]:
    secrets = _secret_fields()
    return tuple(name for name in Settings.model_fields if name not in secrets)


def _check_override_names(kwargs: Mapping[str, Any]) -> None:
    valid = [*_exportable_fields(), *(a for al in _secret_fields().values() for a in al)]
    unknown = sorted(k for k in kwargs if k not in valid and k != "_env_file")
    if unknown:
        raise TypeError(f"unknown settings override(s) {unknown}; valid names: {sorted(valid)}")


def _env_name(field: str) -> str:
    return f"ROBOSEARCH_{field.upper()}"


def _env_string(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, StrEnum):
        return value.value
    return str(value)


def _export_env(settings: Settings, fields: list[str]) -> None:
    for name in fields:
        value: object = getattr(settings, name)
        if value is None:
            os.environ.pop(_env_name(name), None)
        else:
            os.environ[_env_name(name)] = _env_string(value)


def override_settings(**kwargs: Any) -> Settings:
    """Build a new ``Settings`` (environment plus ``kwargs``, which win) and install it as the
    cached instance. The CLI's ``--allow-api`` calls ``override_settings(allow_api=True)``.

    Unknown names raise ``TypeError`` listing the valid ones. Every overridden non-secret field
    is also exported as its ``ROBOSEARCH_*`` environment variable so that spawned worker
    processes see the same configuration (secrets are never exported). The export lasts for the
    process lifetime; use :func:`settings_override` for a scoped override.
    """
    global _installed
    _check_override_names(kwargs)
    new = Settings(**kwargs)  # validate first: nothing is mutated if this raises
    exportable = set(_exportable_fields())
    _export_env(new, [k for k in kwargs if k in exportable])
    _installed = new
    return new


@contextmanager
def settings_override(**kwargs: Any) -> Generator[Settings]:
    """Scoped :func:`override_settings`: restores the previous cached instance *and* the
    previous values of the exported environment variables on exit."""
    global _installed
    _check_override_names(kwargs)
    previous = _installed
    exportable = set(_exportable_fields())
    saved = {_env_name(k): os.environ.get(_env_name(k)) for k in kwargs if k in exportable}
    try:
        yield override_settings(**kwargs)
    finally:
        _installed = previous
        for name, old in saved.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


# --------------------------------------------------------------------------- providers config
_SECRET_SUBSTRINGS: Final[tuple[str, ...]] = ("secret", "password", "passwd")
_SECRET_SUFFIXES: Final[tuple[str, ...]] = ("key", "token")


def _is_secret_like(name: str) -> bool:
    """Heuristic for credential-looking config keys.

    Rejects names containing ``secret``/``password``/``passwd`` or having a word (split on
    non-alphanumerics) that ends in ``key`` or ``token`` (``api_key``, ``apikey``,
    ``auth_token``). Plural ``max_tokens`` and ``keyframe_stride`` are deliberately allowed.
    """
    lower = name.lower()
    if any(sub in lower for sub in _SECRET_SUBSTRINGS):
        return True
    return any(part.endswith(_SECRET_SUFFIXES) for part in re.split(r"[^a-z0-9]+", lower))


def _secret_like_keys(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        mapping = cast("dict[Any, Any]", value)
        for k, v in mapping.items():
            if _is_secret_like(str(k)):
                yield str(k)
            yield from _secret_like_keys(v)
    elif isinstance(value, list):
        for item in cast("list[Any]", value):
            yield from _secret_like_keys(item)


class ProviderTaskConfig(BaseModel):
    """One row of ``configs/providers.yaml`` (CLAUDE.md section 4.5).

    Budget precedence: for an api task the effective cap is ``min(budget_usd,
    Settings.api_budget_usd)`` (see :meth:`effective_budget`); the guard enforces both.
    Credentials never belong here (``extra`` keys that look like secrets are rejected).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: Tier
    provider: str = Field(min_length=1)
    model: str | None = None
    revision: str | None = None
    dims: int | None = Field(default=None, gt=0)
    budget_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    extra: dict[str, Any] = Field(default_factory=dict[str, Any])

    @model_validator(mode="after")
    def _check_tier_requirements(self) -> Self:
        allowed = PROVIDERS_BY_TIER[self.tier]
        if self.provider not in allowed:
            raise ValueError(
                f"provider {self.provider!r} is not valid for tier {self.tier.value!r}; "
                f"allowed: {', '.join(sorted(allowed))}"
            )
        if self.tier is Tier.API and self.budget_usd is None:
            raise ValueError("tier 'api' requires budget_usd")
        if self.tier is Tier.API and not self.model:
            raise ValueError("tier 'api' requires a model")
        secret_keys = sorted(_secret_like_keys(self.extra))
        if secret_keys:
            raise ValueError(
                f"extra must not hold credentials (keys come from env / .env only, "
                f"CLAUDE.md 2.2): {secret_keys}"
            )
        if self.tier is Tier.LOCAL and not self.model:
            raise ValueError("tier 'local' requires a model")
        if (
            self.provider in _SHA_PINNED_PROVIDERS
            and self.revision is not None
            and not _SHA_RE.fullmatch(self.revision)
        ):
            raise ValueError(
                f"revision {self.revision!r} must be a 7-40 char lowercase hex commit sha "
                f"for provider {self.provider!r} (branch names such as 'main' are not pins)"
            )
        return self

    def effective_budget(self, global_budget_usd: float) -> float:
        """Spend cap for this task: ``min(budget_usd, api_budget_usd)``.

        Both caps are enforced by the guard (the per-task ``budget_usd`` here and the global
        ledger cap ``Settings.api_budget_usd``), so the tighter one wins. Non-api tasks may
        spend nothing on an API and return ``0.0``.
        """
        if self.tier is not Tier.API:
            return 0.0
        task_budget = self.budget_usd if self.budget_usd is not None else global_budget_usd
        return min(task_budget, global_budget_usd)

    def manifest_identity(self) -> tuple[str, str, str | None]:
        """``(provider, model, revision)`` for building an ``IndexManifest`` vector field.

        Mock tier returns the synthetic identity ``(provider, "mock", "mock")`` so that every
        vector field has a non-empty model and revision; real tiers return the configured
        values (``revision`` may be ``None`` for non-embedder tasks; embedders always have one).
        """
        if self.tier is Tier.MOCK:
            return (self.provider, "mock", "mock")
        if not self.model:
            raise ValueError(f"provider {self.provider!r} has no model; no manifest identity")
        return (self.provider, self.model, self.revision)


class ProvidersConfig(BaseModel):
    """The six required provider tasks plus the optional ``router_llm_fallback``, the six
    optional embodied-reasoning tasks (ADR-0023 D-6) and the optional ``casp_gen`` (ADR-0024 D-6).

    Unknown task names are rejected and missing required ones are an error. ER tier rules:
    ``mock`` for all six; ``api`` (``gemini_api``, ``budget_usd`` required) for ``er_bench``,
    ``er_judge``, ``er_annotate``, ``media_query`` and ``er_agent``; ``local`` (``mlx_local``,
    pinned ``revision``, no budget) only for ``er_baseline``, which is never ``api``.
    ``casp_gen`` is ``mock`` or ``local`` (``mlx_local``, pinned ``revision``, no budget), never
    ``api``; the row may be absent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_names: ClassVar[tuple[str, ...]] = TASK_NAMES

    text_embed: ProviderTaskConfig
    video_embed: ProviderTaskConfig
    ts_embed: ProviderTaskConfig
    captioner: ProviderTaskConfig
    router_llm: ProviderTaskConfig
    judge: ProviderTaskConfig
    router_llm_fallback: ProviderTaskConfig | None = None
    er_bench: ProviderTaskConfig | None = None
    er_judge: ProviderTaskConfig | None = None
    er_annotate: ProviderTaskConfig | None = None
    media_query: ProviderTaskConfig | None = None
    er_agent: ProviderTaskConfig | None = None
    er_baseline: ProviderTaskConfig | None = None
    casp_gen: ProviderTaskConfig | None = None

    @model_validator(mode="after")
    def _check_task_policies(self) -> Self:
        for name in sorted(_INDEX_EMBED_TASKS):
            conf: ProviderTaskConfig = getattr(self, name)
            if conf.tier is Tier.API:
                raise ValueError(
                    f"{name}: index embeddings must never use the api tier (CLAUDE.md invariant 11)"
                )
            if conf.tier is Tier.LOCAL and not conf.revision:
                raise ValueError(
                    f"{name}: tier 'local' requires a pinned revision so the index manifest "
                    "can record model@revision (CLAUDE.md invariant 12)"
                )
            if conf.tier is Tier.MOCK and conf.dims is None:
                raise ValueError(f"{name}: the mock embedder requires dims")
        for name, conf in self.tasks().items():
            if name not in PROVIDER_TASKS[conf.provider]:
                raise ValueError(
                    f"{name}: provider {conf.provider!r} cannot serve this task; it serves: "
                    f"{', '.join(sorted(PROVIDER_TASKS[conf.provider]))}"
                )
        if self.router_llm.tier is Tier.API:
            raise ValueError(
                "router_llm: the api tier is only allowed as router_llm_fallback "
                "(CLAUDE.md section 2.2: router fallback allowlist)"
            )
        for name in ER_API_TASKS:
            er_conf: ProviderTaskConfig | None = getattr(self, name)
            if er_conf is not None and er_conf.tier is Tier.LOCAL:
                raise ValueError(
                    f"{name}: tier must be 'mock' or 'api' (ADR-0023 D-6), not 'local'"
                )
        baseline = self.er_baseline
        if baseline is not None:
            if baseline.tier is Tier.API:
                raise ValueError(
                    "er_baseline: tier must be 'mock' or 'local' (mlx_local); the baseline "
                    "never uses the api (ADR-0023 D-6)"
                )
            if baseline.budget_usd is not None:
                raise ValueError("er_baseline: a local baseline has no budget_usd")
            if baseline.tier is Tier.LOCAL and not baseline.revision:
                raise ValueError(
                    "er_baseline: tier 'local' requires a pinned revision (the partition id "
                    "carries it, ADR-0023 D-5)"
                )
        casp = self.casp_gen
        if casp is not None:
            if casp.tier is Tier.API:
                raise ValueError(
                    "casp_gen: tier must be 'mock' or 'local' (mlx_local); the api tier is not "
                    "available in this iteration (ADR-0024 D-6, D-13)"
                )
            if casp.budget_usd is not None:
                raise ValueError("casp_gen: a local generator has no budget_usd")
            if casp.tier is Tier.LOCAL and not casp.revision:
                raise ValueError(
                    "casp_gen: tier 'local' requires a pinned revision (the partition id "
                    "carries it, ADR-0024 D-7)"
                )
        return self

    def tasks(self) -> dict[str, ProviderTaskConfig]:
        """All configured tasks (the optional fallback only when present)."""
        found = {name: getattr(self, name) for name in TASK_NAMES}
        return {name: conf for name, conf in found.items() if conf is not None}

    def get(self, task: str) -> ProviderTaskConfig:
        if task not in TASK_NAMES:
            raise KeyError(f"unknown provider task {task!r}; known: {', '.join(TASK_NAMES)}")
        conf: ProviderTaskConfig | None = getattr(self, task)
        if conf is None:
            raise KeyError(f"provider task {task!r} is not configured")
        return conf


class _UniqueKeyLoader(yaml.SafeLoader):
    """``yaml.safe_load`` that rejects duplicate mapping keys instead of keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":  # `<<: *anchor`; flattened by super()
                continue
            key: Hashable = self.construct_object(key_node, deep=deep)  # pyright: ignore[reportUnknownMemberType]
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_providers_config(path: str | Path) -> ProvidersConfig:
    """Parse and validate a providers YAML file; raise :class:`ProvidersConfigError` on failure."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProvidersConfigError(f"cannot read providers config {file_path}: {exc}") from exc
    try:
        raw: object = yaml.load(text, Loader=_UniqueKeyLoader)  # safe subclass
    except yaml.YAMLError as exc:
        raise ProvidersConfigError(f"invalid YAML in {file_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProvidersConfigError(
            f"{file_path}: top level must be a mapping of task name -> config"
        )
    try:
        return ProvidersConfig.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ProvidersConfigError(f"{file_path}: {details}") from exc
