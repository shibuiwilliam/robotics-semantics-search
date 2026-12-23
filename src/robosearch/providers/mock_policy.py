"""Scripted, deterministic mock ``PolicyGenerator`` (task ``casp_gen``, ADR-0024 D-6, D-13).

The mock tier of Code as Search Policies: no model, no network, no filesystem, standard library
only. Every hermetic CaSP test and the generator loop of ``casp/generate.py`` run against it.

Behaviour
---------
* **scripted** (default): ``scripts`` maps a *key* to a reply or a sequence of replies. The key of
  a request is, in this order, (1) the id in an explicit ``TASK_ID: <id>`` marker (searched in the
  user messages from the last to the first, so a repair round whose last message is only the
  observation still finds the marker of the task message) and (2) the sha256 hex of the first user
  message (:func:`prompt_key`). A reply is the RAW text the "model" returns, normally one fenced
  code block (see :func:`fenced`); the provider never extracts code.
* **repair sequences**: the reply index is the number of ``assistant`` messages in the request
  history (a first call gets reply 0, the call after one repair round reply 1, ...); the last reply
  repeats when the history is longer. The index depends on the request only, so the mock is
  stateless, thread-safe and gives the same text for the same request in every run.
* **blind**: a syntactically valid but useless policy (:data:`BLIND_POLICY`) for every request; the
  control arm of "the model sees nothing" tests.
* a key without a script raises ``ProviderError`` (naming the key) unless ``default`` replies are
  configured: a missing script is a test bug, never a silent empty answer.
* a reply longer than ``max_new_tokens`` estimated tokens is cut and reports ``length`` as the
  finish reason (:attr:`MockPolicyGenerator.last_finish_reason`), like a truncated local generation.

Usage accounting is an ESTIMATE, labelled by :data:`TOKEN_ESTIMATE_BASIS`: ``ceil(len(text) / 4)``
per text, no tokenizer. ``cost_usd`` is 0 and ``request_sha256`` is
:attr:`PolicyRequest.content_sha256`.

Task ``extra`` keys (``build_mock_policy_generator``): ``mode`` (``scripted``|``blind``),
``scripts`` (mapping key -> reply or list of replies), ``default`` (a reply or list of replies).
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from robosearch.providers.base import (
    ClosableProviderMixin,
    GenerationResult,
    PolicyRequest,
    ProviderInfo,
    Usage,
)
from robosearch.schemas.errors import ProviderError
from robosearch.settings import ProviderTaskConfig, Tier

__all__ = [
    "BLIND_POLICY",
    "MOCK_CASP_MODEL",
    "TOKEN_ESTIMATE_BASIS",
    "MockPolicyCall",
    "MockPolicyGenerator",
    "build_mock_policy_generator",
    "estimate_tokens",
    "fenced",
    "prompt_key",
]

MOCK_CASP_MODEL: Final = "mock"
TOKEN_ESTIMATE_BASIS: Final = "ceil(len(text) / 4): an estimate, not a tokenizer count"
_CHARS_PER_TOKEN: Final = 4
_TASK_MARKER: Final = re.compile(r"\bTASK_ID:[ \t]*([A-Za-z0-9][A-Za-z0-9._-]*)")

BLIND_POLICY: Final = "```python\ndef policy(ctx, objective):\n    return ctx.result(items=[])\n```"
"""The reply of the ``blind`` mode: valid PolicyPy that searches nothing and returns no items."""

PolicyMode = Literal["scripted", "blind"]


def fenced(code: str) -> str:
    """``code`` as one fenced ``python`` block (the shape the generator loop extracts)."""
    return f"```python\n{code.strip(chr(10))}\n```"


def estimate_tokens(text: str) -> int:
    """Mock-tier token estimate ``ceil(len(text) / 4)`` (see :data:`TOKEN_ESTIMATE_BASIS`)."""
    return -(-len(text) // _CHARS_PER_TOKEN)


def prompt_key(request: PolicyRequest) -> str:
    """sha256 hex of the first user message: the marker-free script key of a request."""
    return hashlib.sha256(request.messages[0].content.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MockPolicyCall:
    """One recorded call: the matched ``key`` (``None`` in blind mode), the reply index used, the
    request key and the finish reason."""

    key: str | None
    reply_index: int
    request_sha256: str
    finish_reason: str


def _replies(value: str | Sequence[str], what: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    replies = tuple(value)
    if not replies:
        raise ValueError(f"{what}: a sequence of replies must not be empty")
    for reply in replies:
        if not isinstance(reply, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"{what}: replies must be str, got {type(reply).__name__}")
    return replies


class MockPolicyGenerator(ClosableProviderMixin):
    """Scripted ``PolicyGenerator`` (see the module docstring)."""

    token_estimate_basis: Final = TOKEN_ESTIMATE_BASIS

    def __init__(
        self,
        scripts: Mapping[str, str | Sequence[str]] | None = None,
        *,
        mode: PolicyMode = "scripted",
        default: str | Sequence[str] | None = None,
        task: str = "casp_gen",
    ) -> None:
        if mode not in ("scripted", "blind"):
            raise ValueError(f"mode must be 'scripted' or 'blind', got {mode!r}")
        self._mode: PolicyMode = mode
        self._scripts: dict[str, tuple[str, ...]] = {
            key: _replies(value, f"script {key!r}") for key, value in (scripts or {}).items()
        }
        self._default = None if default is None else _replies(default, "default")
        self._task = task
        self._lock = threading.Lock()
        self._calls: list[MockPolicyCall] = []

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="mock", model=MOCK_CASP_MODEL, revision="mock", tier=Tier.MOCK, task=self._task
        )

    @property
    def mode(self) -> PolicyMode:
        return self._mode

    @property
    def calls(self) -> tuple[MockPolicyCall, ...]:
        """Every call so far, in completion order."""
        with self._lock:
            return tuple(self._calls)

    @property
    def last_finish_reason(self) -> str | None:
        """``stop`` or ``length`` of the most recent call (``None`` before the first)."""
        with self._lock:
            return self._calls[-1].finish_reason if self._calls else None

    @staticmethod
    def task_key(request: PolicyRequest) -> str | None:
        """The ``TASK_ID`` marker of the request (last user message first), or ``None``."""
        for message in reversed(request.messages):
            if message.role != "user":
                continue
            found = _TASK_MARKER.search(message.content)
            if found is not None:
                return found.group(1)
        return None

    def _select(self, request: PolicyRequest) -> tuple[str | None, tuple[str, ...]]:
        if self._mode == "blind":
            return None, (BLIND_POLICY,)
        for key in (self.task_key(request), prompt_key(request)):
            if key is not None and key in self._scripts:
                return key, self._scripts[key]
        if self._default is not None:
            return "<default>", self._default
        marker = self.task_key(request)
        raise ProviderError(
            f"mock casp_gen has no script for TASK_ID {marker!r} or prompt key "
            f"{prompt_key(request)[:12]}...; scripted keys: {sorted(self._scripts)}"
        )

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        if not isinstance(request, PolicyRequest):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"request must be a PolicyRequest, got {type(request).__name__}")
        if timeout_sec is not None and not timeout_sec > 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        key, replies = self._select(request)
        history = sum(1 for message in request.messages if message.role == "assistant")
        index = min(history, len(replies) - 1)
        text = replies[index]
        limit = request.max_new_tokens * _CHARS_PER_TOKEN
        finish = "stop"
        if len(text) > limit:
            text, finish = text[:limit], "length"
        usage = Usage(
            calls=1,
            input_tokens=estimate_tokens(request.system)
            + sum(estimate_tokens(m.content) for m in request.messages),
            output_tokens=estimate_tokens(text),
            cost_usd=0.0,
        )
        sha = request.content_sha256
        with self._lock:
            self._calls.append(MockPolicyCall(key, index, sha, finish))
        return GenerationResult(text=text, usage=usage, request_sha256=sha)


def _extra_replies(value: object, what: str) -> str | Sequence[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        items: list[str] = []
        for item in value:  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(item, str):
                raise ValueError(f"extra.{what}: replies must be str, got {item!r}")
            items.append(item)
        return items
    raise ValueError(f"extra.{what} must be a str or a list of str, got {value!r}")


def build_mock_policy_generator(
    cfg: ProviderTaskConfig, *, task: str = "casp_gen"
) -> MockPolicyGenerator:
    """The mock ``casp_gen`` of a config row (extra keys ``mode``, ``scripts``, ``default``)."""
    extra = cfg.extra
    mode = extra.get("mode", "scripted")
    if mode not in ("scripted", "blind"):
        raise ValueError(f"extra.mode must be 'scripted' or 'blind', got {mode!r}")
    raw_scripts = extra.get("scripts", {})
    if not isinstance(raw_scripts, Mapping):
        raise ValueError(f"extra.scripts must be a mapping of key -> replies, got {raw_scripts!r}")
    scripts: dict[str, str | Sequence[str]] = {}
    for key, value in raw_scripts.items():  # pyright: ignore[reportUnknownVariableType]
        scripts[str(key)] = _extra_replies(value, f"scripts[{key!r}]")  # pyright: ignore[reportUnknownArgumentType]
    raw_default = extra.get("default")
    return MockPolicyGenerator(
        scripts,
        mode=mode,
        default=None if raw_default is None else _extra_replies(raw_default, "default"),
        task=task,
    )
