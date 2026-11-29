"""``ollama`` provider: local LLM/VLM over the Ollama HTTP API (CLAUDE.md 2.2, 4.5).

``OllamaGenerator`` serves ``captioner`` (with images), ``router_llm`` / ``router_llm_fallback`` and
``judge`` through :class:`GenerativeMixin`. The user runs ``ollama serve``; a refused connection
raises ``ProviderUnavailableError`` saying so. Requests are deterministic (temperature 0, fixed
seed) and structured calls pass the pydantic JSON schema as Ollama's ``format``.

Safety: the base URL (``extra.base_url``, default ``http://127.0.0.1:11434``) must be a loopback
host unless ``extra.allow_remote`` is true. Nothing is logged (prompts, frames and responses are
never written anywhere); error messages carry the status code and Ollama's short error string
only. ``timeout_sec`` bounds each HTTP request (connect <= 5 s, read = ``timeout_sec``).

Task ``extra`` keys: base_url, allow_remote, max_new_tokens, seed, keep_alive, num_ctx,
default_timeout_sec. ``revision`` is a free-form tag appended to ``model`` when the model name has
no ``:tag`` yet.
"""

from __future__ import annotations

import base64
import ipaddress
from collections.abc import Mapping, Sequence
from typing import Any, Final
from urllib.parse import urlsplit

import httpx
import numpy as np
from numpy.typing import NDArray

from robosearch.providers._extra import extra_bool, extra_float, extra_int, extra_str
from robosearch.providers._generative import GenerativeMixin
from robosearch.providers._images import check_frame, encode_png
from robosearch.providers.base import ProviderInfo
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import ProviderTaskConfig, Tier

__all__ = ["DEFAULT_BASE_URL", "OllamaGenerator"]

_OLLAMA: Final = "ollama"
DEFAULT_BASE_URL: Final = "http://127.0.0.1:11434"
_LOOPBACK_NAMES: Final = frozenset({"localhost", "localhost.localdomain"})
_CONNECT_TIMEOUT_SEC: Final = 5.0
_MAX_ERROR_CHARS: Final = 300


def _is_loopback(host: str) -> bool:
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _validate_base_url(base_url: str, *, allow_remote: bool) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"extra.base_url must be an http(s) URL with a host, got {base_url!r}")
    if parts.username or parts.password:
        raise ValueError("extra.base_url must not embed credentials")
    if not allow_remote and not _is_loopback(parts.hostname):
        raise ValueError(
            f"extra.base_url host {parts.hostname!r} is not loopback; set extra.allow_remote: true "
            "to use a non-local Ollama server (local-first, CLAUDE.md 2.1)"
        )
    return base_url.rstrip("/")


class OllamaGenerator(GenerativeMixin):
    """Ollama chat client implementing ``Captioner``, ``StructuredLLM`` and ``Judge``."""

    def __init__(
        self,
        cfg: ProviderTaskConfig,
        *,
        task: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if cfg.provider != _OLLAMA or cfg.tier is not Tier.LOCAL:
            raise ValueError(
                f"ollama requires tier 'local' and provider 'ollama', got "
                f"{cfg.tier.value!r}/{cfg.provider!r} for task {task!r}"
            )
        if cfg.model is None:
            raise ValueError(f"{task}: ollama requires a model")
        extra: Mapping[str, object] = dict(cfg.extra)
        self._task = task
        self._cfg_model = cfg.model
        self._revision = cfg.revision
        self._model_name = (
            f"{cfg.model}:{cfg.revision}" if cfg.revision and ":" not in cfg.model else cfg.model
        )
        allow_remote = extra_bool(extra, "allow_remote", False)
        self._base_url = _validate_base_url(
            extra_str(extra, "base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL,
            allow_remote=allow_remote,
        )
        self._max_new_tokens = extra_int(extra, "max_new_tokens", 512)
        self._seed = extra_int(extra, "seed", 0, minimum=0)
        self._keep_alive = extra_str(extra, "keep_alive", "5m") or "5m"
        self._num_ctx: int | None = (
            None if extra.get("num_ctx") is None else extra_int(extra, "num_ctx", 4096)
        )
        default_timeout = extra_float(extra, "default_timeout_sec", 300.0)
        if default_timeout <= 0:
            raise ValueError("extra.default_timeout_sec must be > 0")
        self._default_timeout_sec = default_timeout
        self._transport = transport
        self._client: httpx.Client | None = None
        self._closed = False

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider=_OLLAMA,
            model=self._cfg_model,
            revision=self._revision,
            dims=None,
            tier=Tier.LOCAL,
            task=self._task,
        )

    def _http(self) -> httpx.Client:
        if self._closed:
            raise ProviderUnavailableError(f"ollama provider for {self._task} is closed")
        if self._client is None:
            self._client = httpx.Client(
                base_url=self._base_url, transport=self._transport, trust_env=False
            )
        return self._client

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._client is not None:
            self._client.close()
            self._client = None

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:
        if timeout_sec is not None and not timeout_sec > 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        for frame in images:
            check_frame(frame)
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = [base64.b64encode(encode_png(f)).decode("ascii") for f in images]
        options: dict[str, Any] = {
            "temperature": 0,
            "seed": self._seed,
            "num_predict": self._max_new_tokens,
        }
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": [message],
            "stream": False,
            "options": options,
            "keep_alive": self._keep_alive,
        }
        if json_schema is not None:
            payload["format"] = dict(json_schema)
        read = timeout_sec if timeout_sec is not None else self._default_timeout_sec
        timeout = httpx.Timeout(read, connect=min(_CONNECT_TIMEOUT_SEC, read))
        client = self._http()
        try:
            response = client.post("/api/chat", json=payload, timeout=timeout)
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"cannot reach Ollama at {self._base_url}: run `ollama serve` "
                f"(and `ollama pull {self._model_name}`)"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                f"Ollama request exceeded timeout_sec={read} for model {self._model_name}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Ollama request failed: {type(exc).__name__}") from exc
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> str:
        if response.status_code == 404:
            raise ProviderUnavailableError(
                f"Ollama has no model {self._model_name!r}: run `ollama pull {self._model_name}`"
            )
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                f"Ollama returned HTTP {response.status_code}: {self._error_text(response)}"
            )
        try:
            body: object = response.json()
        except ValueError as exc:
            raise ProviderError("Ollama returned a non-JSON response") from exc
        if isinstance(body, dict):
            message: object = body.get("message")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if isinstance(message, dict):
                content: object = message.get("content")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                if isinstance(content, str):
                    return content
        raise ProviderError("Ollama response has no message.content string")

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        try:
            body: object = response.json()
        except ValueError:
            return "<non-JSON error body>"
        if isinstance(body, dict):
            err: object = body.get("error")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if isinstance(err, str):
                return err[:_MAX_ERROR_CHARS]
        return "<no error message>"
