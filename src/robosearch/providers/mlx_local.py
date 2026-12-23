"""``mlx_local`` providers: MLX models on Apple silicon (darwin only), CLAUDE.md 2.2, 4.5.

The module imports everywhere; constructing a provider on a non-darwin platform raises
``ProviderUnavailableError``. ``mlx``, ``mlx_lm`` and ``mlx_vlm`` are imported lazily on first use
and models are loaded from the LOCAL Hugging Face cache at the pinned ``revision`` (offline-first;
a missing model raises ``ProviderUnavailableError`` naming ``model@revision``).

* :class:`MlxGenerator` (``captioner`` / ``router_llm`` / ``judge``): ``mlx-lm`` (text) or
  ``mlx-vlm`` (images), greedy decoding, ``max_new_tokens`` bounded, ``timeout_sec`` polled between
  generated tokens. ``StructuredLLM`` is grammar-free: the prompt carries the schema, output is
  extracted and validated with bounded corrective retries (``GenerativeMixin``).
* :class:`MlxPolicyGenerator` (``casp_gen``, ADR-0024 D-6): ``mlx-lm`` multi-turn chat completion
  (system + alternating user/assistant messages through the tokenizer's chat template), greedy
  decoding, the RAW text back (no code extraction), token counts and the finish reason of the call.
* :class:`MlxTextEmbedder` (``text_embed``): hidden-state pooling of an ``mlx-lm`` model (mean or
  last token, ``extra.pooling``, optional ``extra.append_eos``), one text per forward pass (no
  padding, so results never depend on batch composition). Use an embedding-trained checkpoint
  (e.g. a Qwen3-Embedding MLX conversion); a plain chat LLM works mechanically but its vectors
  are not semantically useful.

Task ``extra`` keys: model_class (llm|vlm; generators), max_new_tokens, max_seq_length,
pooling (mean|last), append_eos, query_prefix, document_prefix, allow_download.

All MLX work of an instance runs on one dedicated worker thread (``SingleThreadRunner``).
"""

from __future__ import annotations

import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.providers._extra import extra_bool, extra_int, extra_str
from robosearch.providers._generative import Deadline, GenerativeMixin
from robosearch.providers._hf.runtime import import_module
from robosearch.providers._hf.snapshot import resolve_local_snapshot
from robosearch.providers._images import check_frame, encode_png
from robosearch.providers._mlx.runner import SingleThreadRunner
from robosearch.providers.base import (
    ClosableProviderMixin,
    EmbedRole,
    GenerationResult,
    PolicyRequest,
    ProviderInfo,
    Usage,
)
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import ProviderTaskConfig, Tier

__all__ = ["MlxGenerator", "MlxPolicyGenerator", "MlxTextEmbedder", "PolicyCallStats"]

_MLX: Final = "mlx_local"
_EPS: Final = 1e-12
_VLM_TASKS: Final = frozenset({"captioner"})


def _require_darwin() -> None:
    if sys.platform != "darwin":
        raise ProviderUnavailableError("mlx_local only runs on macOS (Apple silicon)")


def _check_config(task: str, cfg: ProviderTaskConfig) -> str:
    if cfg.provider != _MLX or cfg.tier is not Tier.LOCAL:
        raise ValueError(
            f"mlx_local requires tier 'local' and provider 'mlx_local', got "
            f"{cfg.tier.value!r}/{cfg.provider!r} for task {task!r}"
        )
    if cfg.model is None:
        raise ValueError(f"{task}: mlx_local requires a model")
    return cfg.model


def _clear_mlx_cache() -> None:
    mx: Any = import_module("mlx.core")
    clear: Any = getattr(mx, "clear_cache", None)
    if clear is None:  # mlx < 0.24
        clear = mx.metal.clear_cache
    clear()


class _MlxBase(ClosableProviderMixin):
    def __init__(self, task: str, cfg: ProviderTaskConfig) -> None:
        _require_darwin()
        self._task = task
        self._model_id = _check_config(task, cfg)
        self._revision = cfg.revision
        self._cfg_dims = cfg.dims
        self._extra: Mapping[str, object] = dict(cfg.extra)
        self._allow_download = extra_bool(self._extra, "allow_download", False)
        self._runner = SingleThreadRunner(task)
        self._loaded = False
        self._closed = False
        self._dims: int | None = cfg.dims

    @property
    def info(self) -> ProviderInfo:
        if self._dims is None and self._wants_dims():
            self._ensure_loaded()
        return ProviderInfo(
            provider=_MLX,
            model=self._model_id,
            revision=self._revision,
            dims=self._dims,
            tier=Tier.LOCAL,
            task=self._task,
        )

    def _wants_dims(self) -> bool:
        return False

    def _ensure_loaded(self) -> None:
        if self._closed:
            raise ProviderUnavailableError(f"{_MLX} provider for {self._task} is closed")
        if self._loaded:
            return
        path = resolve_local_snapshot(
            self._model_id, self._revision, allow_download=self._allow_download
        )

        def _load() -> None:
            self._load(path)

        try:
            self._runner.run(_load)
        except ProviderError:
            self._runner.run(self._release)
            raise
        except Exception as exc:
            self._runner.run(self._release)
            pin = f"{self._model_id}@{self._revision}" if self._revision else self._model_id
            raise ProviderUnavailableError(f"failed to load {pin}: {exc}") from exc
        self._loaded = True

    def _load(self, path: str) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _release(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        was_loaded = self._loaded
        self._loaded = False

        def _free() -> None:
            self._release()
            if was_loaded:
                _clear_mlx_cache()

        self._runner.run(_free)
        self._runner.shutdown()

    def _check_dims(self, actual: int) -> None:
        if self._cfg_dims is not None and self._cfg_dims != actual:
            raise ProviderError(
                f"{self._model_id}: configured dims={self._cfg_dims} but the model produces "
                f"{actual}; fix configs/providers.yaml (embedding-space integrity, inv. 12)"
            )
        self._dims = actual


# ----------------------------------------------------------------------------- generator
class MlxGenerator(_MlxBase, GenerativeMixin):
    """``mlx-lm`` / ``mlx-vlm`` generator serving ``Captioner``, ``StructuredLLM`` and ``Judge``."""

    def __init__(self, cfg: ProviderTaskConfig, *, task: str) -> None:
        super().__init__(task, cfg)
        default_class = "vlm" if task in _VLM_TASKS else "llm"
        model_class = extra_str(self._extra, "model_class", default_class)
        if model_class not in ("llm", "vlm"):
            raise ValueError(f"extra.model_class must be llm|vlm, got {model_class!r}")
        self._model_class: str = model_class
        self._max_new_tokens = extra_int(self._extra, "max_new_tokens", 256)
        self._model: Any = None
        self._processor: Any = None  # tokenizer (llm) or processor (vlm)

    def _load(self, path: str) -> None:
        if self._model_class == "vlm":
            vlm: Any = import_module("mlx_vlm")
            self._model, self._processor = vlm.load(path)
        else:
            lm: Any = import_module("mlx_lm")
            self._model, self._processor = lm.load(path)

    def _release(self) -> None:
        self._model = None
        self._processor = None

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:
        del json_schema  # grammar-free: the prompt carries the schema
        for frame in images:
            check_frame(frame)
        if images and self._model_class != "vlm":
            raise ValueError(f"{self._task}: images were given but model_class is 'llm'")
        self._ensure_loaded()
        deadline = Deadline(timeout_sec)  # loading does not count against the timeout

        def _run() -> str:
            if self._model_class == "vlm":
                return self._generate_vlm(prompt, images, deadline)
            return self._generate_llm(prompt, deadline)

        return self._runner.run(_run)

    def _timeout(self, deadline: Deadline) -> ProviderUnavailableError:
        return ProviderUnavailableError(
            f"{self._model_id}: generation exceeded timeout_sec={deadline.timeout_sec}"
        )

    def _generate_llm(self, prompt: str, deadline: Deadline) -> str:
        lm: Any = import_module("mlx_lm")
        tokenizer: Any = self._processor
        text: str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        )
        pieces: list[str] = []
        # default sampler is argmax (temperature 0): deterministic
        for response in lm.stream_generate(
            self._model, tokenizer, text, max_tokens=self._max_new_tokens
        ):
            pieces.append(str(response.text))
            if deadline.expired():
                raise self._timeout(deadline)
        return "".join(pieces)

    def _generate_vlm(
        self, prompt: str, images: Sequence[NDArray[np.uint8]], deadline: Deadline
    ) -> str:
        vlm: Any = import_module("mlx_vlm")
        with tempfile.TemporaryDirectory(prefix="robosearch-mlx-") as tmp:
            paths: list[str] = []
            for i, frame in enumerate(images):
                path = Path(tmp) / f"frame{i:03d}.png"
                path.write_bytes(encode_png(frame))
                paths.append(str(path))
            formatted: str = vlm.apply_chat_template(
                self._processor, self._model.config, prompt, num_images=len(paths)
            )
            pieces: list[str] = []
            for result in vlm.stream_generate(
                self._model,
                self._processor,
                formatted,
                image=paths or None,
                max_tokens=self._max_new_tokens,
                temperature=0.0,
            ):
                pieces.append(str(result.text))
                if deadline.expired():
                    raise self._timeout(deadline)
            return "".join(pieces)


# ----------------------------------------------------------------------------- policy generator
_DEFAULT_POLICY_MAX_NEW_TOKENS: Final = 1024


@dataclass(frozen=True, slots=True)
class PolicyCallStats:
    """Measurements of one :meth:`MlxPolicyGenerator.generate` call (never part of a result key).

    ``finish_reason`` is ``stop`` (the model emitted an end token) or ``length`` (generation stopped
    at ``max_new_tokens``: the text is probably truncated). The speeds are ``None`` when the
    backend did not report them.
    """

    prompt_tokens: int
    generated_tokens: int
    finish_reason: str
    prompt_tps: float | None = None
    generation_tps: float | None = None
    peak_memory_gb: float | None = None


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


class MlxPolicyGenerator(_MlxBase):
    """``PolicyGenerator`` (task ``casp_gen``) on an ``mlx-lm`` chat model, greedy decoding.

    Loads lazily from the local snapshot at the pinned revision (never a download unless
    ``extra.allow_download``), runs all MLX work on one worker thread (calls are serialised) and
    returns the raw generated text. ``extra.max_new_tokens`` (default 1024) is the CAP of the row:
    a request asking for more raises ``ValueError`` (the options hash must stay honest), a request
    asking for fewer is honoured. ``timeout_sec`` is polled between generated tokens (the prefill of
    a long prompt is not interruptible, as for :class:`MlxGenerator`). Greedy decoding is a
    configuration, not a bit-for-bit promise (ADR-0024 D-6).

    :attr:`last_finish_reason` and :attr:`last_stats` describe the most recent completed call.
    """

    def __init__(self, cfg: ProviderTaskConfig, *, task: str = "casp_gen") -> None:
        super().__init__(task, cfg)
        model_class = extra_str(self._extra, "model_class", "llm")
        if model_class != "llm":
            raise ValueError(f"{task}: extra.model_class must be 'llm', got {model_class!r}")
        self._max_new_tokens_cap = extra_int(
            self._extra, "max_new_tokens", _DEFAULT_POLICY_MAX_NEW_TOKENS
        )
        if self._max_new_tokens_cap < 1:
            raise ValueError(f"{task}: extra.max_new_tokens must be >= 1")
        self._model: Any = None
        self._tokenizer: Any = None
        self._stats_lock = threading.Lock()
        self._last_stats: PolicyCallStats | None = None

    def _load(self, path: str) -> None:
        lm: Any = import_module("mlx_lm")
        self._model, self._tokenizer = lm.load(path)

    def _release(self) -> None:
        self._model = None
        self._tokenizer = None

    @property
    def last_stats(self) -> PolicyCallStats | None:
        with self._stats_lock:
            return self._last_stats

    @property
    def last_finish_reason(self) -> str | None:
        stats = self.last_stats
        return None if stats is None else stats.finish_reason

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        if not isinstance(request, PolicyRequest):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"request must be a PolicyRequest, got {type(request).__name__}")
        if request.max_new_tokens > self._max_new_tokens_cap:
            raise ValueError(
                f"{self._task}: request.max_new_tokens={request.max_new_tokens} exceeds the "
                f"configured cap extra.max_new_tokens={self._max_new_tokens_cap}"
            )
        self._ensure_loaded()
        deadline = Deadline(timeout_sec)  # loading does not count against the timeout

        def _run() -> tuple[str, PolicyCallStats]:
            return self._generate(request, deadline)

        text, stats = self._runner.run(_run)
        with self._stats_lock:
            self._last_stats = stats
        usage = Usage(
            calls=1,
            input_tokens=stats.prompt_tokens,
            output_tokens=stats.generated_tokens,
            cost_usd=0.0,
        )
        return GenerationResult(text=text, usage=usage, request_sha256=request.content_sha256)

    def _generate(self, request: PolicyRequest, deadline: Deadline) -> tuple[str, PolicyCallStats]:
        lm: Any = import_module("mlx_lm")
        tokenizer: Any = self._tokenizer
        chat: list[dict[str, str]] = [{"role": "system", "content": request.system}]
        chat.extend({"role": m.role, "content": m.content} for m in request.messages)
        prompt: str = tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False
        )
        pieces: list[str] = []
        last: Any = None
        # no sampler argument: the mlx_lm default is argmax (temperature 0), as in MlxGenerator
        for response in lm.stream_generate(
            self._model, tokenizer, prompt, max_tokens=request.max_new_tokens
        ):
            pieces.append(str(response.text))
            last = response
            if deadline.expired():
                raise ProviderUnavailableError(
                    f"{self._model_id}: generation exceeded timeout_sec={deadline.timeout_sec}"
                )
        text = "".join(pieces)
        prompt_tokens = getattr(last, "prompt_tokens", None)
        if not isinstance(prompt_tokens, int):
            prompt_tokens = len(tokenizer.encode(prompt))
        generated = getattr(last, "generation_tokens", None)
        if not isinstance(generated, int):
            generated = len(tokenizer.encode(text)) if text else 0
        finish = getattr(last, "finish_reason", None)
        if finish not in ("stop", "length"):
            # a backend that does not report it: reaching the cap means the text was cut
            finish = "length" if generated >= request.max_new_tokens else "stop"
        stats = PolicyCallStats(
            prompt_tokens=prompt_tokens,
            generated_tokens=generated,
            finish_reason=str(finish),
            prompt_tps=_optional_float(getattr(last, "prompt_tps", None)),
            generation_tps=_optional_float(getattr(last, "generation_tps", None)),
            peak_memory_gb=_optional_float(getattr(last, "peak_memory", None)),
        )
        return text, stats


# ----------------------------------------------------------------------------- text embedder
class MlxTextEmbedder(_MlxBase):
    """Hidden-state pooling embedder over an ``mlx-lm`` model (see module docstring)."""

    def __init__(self, cfg: ProviderTaskConfig, *, task: str = "text_embed") -> None:
        super().__init__(task, cfg)
        pooling = extra_str(self._extra, "pooling", "mean")
        if pooling not in ("mean", "last"):
            raise ValueError(f"extra.pooling must be mean|last, got {pooling!r}")
        self._pooling: str = pooling
        self._append_eos = extra_bool(self._extra, "append_eos", False)
        self._max_seq_length = extra_int(self._extra, "max_seq_length", 512)
        self._query_prefix = extra_str(self._extra, "query_prefix", "") or ""
        self._document_prefix = extra_str(self._extra, "document_prefix", "") or ""
        self._model: Any = None
        self._tokenizer: Any = None

    def _wants_dims(self) -> bool:
        return True

    def _load(self, path: str) -> None:
        lm: Any = import_module("mlx_lm")
        model, tokenizer = lm.load(path)
        if not callable(getattr(model, "model", None)):
            raise ProviderError(f"{self._model_id}: no hidden-state backbone `model.model`")
        self._model, self._tokenizer = model, tokenizer
        probe = self._embed_one("probe")
        self._check_dims(int(probe.shape[0]))

    def _release(self) -> None:
        self._model = None
        self._tokenizer = None

    def _embed_one(self, text: str) -> NDArray[np.float64]:
        mx: Any = import_module("mlx.core")
        ids: list[int] = list(self._tokenizer.encode(text))
        if self._append_eos:
            eos: Any = getattr(self._tokenizer, "eos_token_id", None)
            if eos is not None:
                ids.append(int(eos))
        ids = ids[-self._max_seq_length :]
        hidden: Any = self._model.model(mx.array([ids]))  # shape: (1, L, D)
        pooled: Any = hidden[0, -1] if self._pooling == "last" else hidden[0].mean(axis=0)
        pooled = pooled.astype(mx.float32)
        mx.eval(pooled)
        return np.array(pooled, dtype=np.float64)

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        untyped: object = texts
        if isinstance(untyped, str):
            raise TypeError("texts must be a sequence of str, not a single str")
        if role not in ("query", "document"):
            raise ValueError(f"role must be 'query' or 'document', got {role!r}")
        prefix = self._query_prefix if role == "query" else self._document_prefix
        self._ensure_loaded()

        def _run() -> NDArray[np.float32]:
            dims = self._dims
            assert dims is not None
            out = np.zeros((len(texts), dims), dtype=np.float64)
            for i, text in enumerate(texts):
                if text.strip():
                    out[i] = self._embed_one(prefix + text)
            finite = np.isfinite(out).all(axis=1)
            safe = np.where(finite[:, None], out, 0.0)
            norms = np.linalg.norm(safe, axis=1, keepdims=True)
            ok = norms > _EPS
            normed = np.where(ok, safe / np.where(ok, norms, 1.0), 0.0)
            return np.ascontiguousarray(normed, dtype=np.float32)

        return self._runner.run(_run)
