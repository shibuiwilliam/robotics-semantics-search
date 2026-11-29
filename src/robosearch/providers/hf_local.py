"""``hf_local`` providers: Hugging Face models on-device (MPS / CPU / CUDA), CLAUDE.md 2.2, 4.5.

Everything here is lazy: importing this module never imports torch or transformers; the model is
loaded on first use (or on ``info`` when ``dims`` is not configured) and freed by ``close()``.
Models are resolved from the LOCAL Hugging Face cache at the pinned ``revision`` (offline-first,
invariants 11-13); a model that is not cached raises ``ProviderUnavailableError`` naming
``model@revision`` and never reaches the network unless ``extra.allow_download`` is set.

Providers
* :class:`HfTextEmbedder` (``text_embed``): sentence-transformers (default) or plain
  transformers with mean/cls pooling; E5-style query/document prefixes come from ``extra``.
* :class:`HfImageTextEmbedder` (``video_embed``): SigLIP / SigLIP2 / CLIP via ``AutoModel``;
  one row per frame, text and images in the same space.
* :class:`HfGenerator` (``captioner`` / ``router_llm`` / ``judge``): a small VLM or causal LM,
  greedy decoding, bounded ``max_new_tokens``; serves ``Captioner``, ``StructuredLLM`` and
  ``Judge`` through :class:`GenerativeMixin`.

Task ``extra`` keys (all optional)
  text_embed:  backend (sentence_transformers|transformers), query_prefix, document_prefix,
               batch_size, max_seq_length, pooling (mean|cls; transformers backend)
  video_embed: batch_size, query_prefix, document_prefix, text_max_length, text_padding
               (max_length|longest)
  generators:  model_class (causal_lm|image_text_to_text), max_new_tokens, dtype
               (auto|float32|float16|bfloat16)
  all:         allow_download (default false)

Output contract (``providers/base.py``): ``(N, D)`` float32 C-contiguous, L2-normalised rows;
blank text and an all-black frame give ZERO rows; non-finite model output also becomes a zero
row (never NaN reaches the index).

Thread safety: one lock serialises load / encode / generate / close per provider instance.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.providers._extra import extra_bool, extra_int, extra_str
from robosearch.providers._generative import Deadline, GenerativeMixin
from robosearch.providers._hf.runtime import (
    clear_device_cache,
    import_module,
    import_torch,
    resolve_torch_device,
)
from robosearch.providers._hf.snapshot import resolve_local_snapshot
from robosearch.providers._images import check_frame
from robosearch.providers.base import (
    ClosableProviderMixin,
    EmbedRole,
    ProviderInfo,
)
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import DeviceChoice, ProviderTaskConfig, Tier

__all__ = ["HfGenerator", "HfImageTextEmbedder", "HfTextEmbedder"]

_HF: Final = "hf_local"
_EPS: Final = 1e-12
_SIGLIP_TYPES: Final = frozenset({"siglip", "siglip2"})
_SIGLIP_TEXT_LEN: Final = 64


# ----------------------------------------------------------------------------- shared helpers
def _l2_rows(x: NDArray[np.float64]) -> NDArray[np.float32]:
    """L2-normalise rows to float32; zero-norm and non-finite rows become exact zero rows."""
    finite = np.isfinite(x).all(axis=1)
    safe = np.where(finite[:, None], x, 0.0)
    norms = np.linalg.norm(safe, axis=1, keepdims=True)
    ok = (norms > _EPS) & finite[:, None]
    out = np.where(ok, safe / np.where(ok, norms, 1.0), 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _check_texts(texts: Sequence[str]) -> None:
    untyped: object = texts  # a bare str is a Sequence[str] of characters: reject it explicitly
    if isinstance(untyped, str):
        raise TypeError("texts must be a sequence of str, not a single str")


def _check_config(task: str, cfg: ProviderTaskConfig, allowed: frozenset[str] | None = None) -> str:
    if cfg.provider != _HF or cfg.tier is not Tier.LOCAL:
        raise ValueError(
            f"hf_local requires tier 'local' and provider 'hf_local', got "
            f"{cfg.tier.value!r}/{cfg.provider!r} for task {task!r}"
        )
    if cfg.model is None:
        raise ValueError(f"{task}: hf_local requires a model")
    if allowed is not None and task not in allowed:
        raise ValueError(f"{task}: not served by this hf_local class (allowed: {sorted(allowed)})")
    return cfg.model


def _pooled(output: object) -> Any:
    """The feature tensor of ``get_*_features`` (a tensor in v4, a ModelOutput in v5)."""
    pooled: Any = getattr(output, "pooler_output", None)
    return output if pooled is None else pooled


def _to_numpy(tensor: Any) -> NDArray[np.float64]:
    return np.asarray(tensor.detach().float().cpu().numpy(), dtype=np.float64)


class _HfBase(ClosableProviderMixin):
    """Lazy load + lock + close shared by the three provider classes."""

    def __init__(
        self,
        task: str,
        cfg: ProviderTaskConfig,
        device: DeviceChoice,
        *,
        allowed_tasks: frozenset[str] | None = None,
    ) -> None:
        self._task = task
        self._model_id = _check_config(task, cfg, allowed_tasks)
        self._revision = cfg.revision
        self._cfg_dims = cfg.dims
        self._extra: Mapping[str, object] = dict(cfg.extra)
        self._device_choice = DeviceChoice(device)
        self._allow_download = extra_bool(self._extra, "allow_download", False)
        self._lock = threading.RLock()
        self._device: str | None = None
        self._loaded = False
        self._closed = False
        self._dims: int | None = cfg.dims

    # -- identity
    @property
    def info(self) -> ProviderInfo:
        if self._dims is None and self._wants_dims():
            with self._lock:
                self._ensure_loaded()
        return ProviderInfo(
            provider=_HF,
            model=self._model_id,
            revision=self._revision,
            dims=self._dims,
            tier=Tier.LOCAL,
            task=self._task,
        )

    def _wants_dims(self) -> bool:
        return False

    @property
    def device(self) -> str | None:
        """Resolved torch device once loaded (``None`` before the first use)."""
        return self._device

    # -- lifecycle
    def _ensure_loaded(self) -> None:
        if self._closed:
            raise ProviderUnavailableError(f"{_HF} provider for {self._task} is closed")
        if self._loaded:
            return
        self._device = resolve_torch_device(self._device_choice)
        path = resolve_local_snapshot(
            self._model_id, self._revision, allow_download=self._allow_download
        )
        try:
            self._load(path, self._device)
        except ProviderError:
            self._release()
            raise
        except Exception as exc:
            self._release()
            pin = f"{self._model_id}@{self._revision}" if self._revision else self._model_id
            raise ProviderUnavailableError(
                f"failed to load {pin} on {self._device}: {exc}"
            ) from exc
        self._loaded = True

    def _load(self, path: str, device: str) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _release(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            device = self._device
            was_loaded = self._loaded
            self._release()
            self._loaded = False
        if was_loaded and device is not None:
            clear_device_cache(device)

    def _check_dims(self, actual: int) -> None:
        if self._cfg_dims is not None and self._cfg_dims != actual:
            raise ProviderError(
                f"{self._model_id}: configured dims={self._cfg_dims} but the model produces "
                f"{actual}; fix configs/providers.yaml (embedding-space integrity, inv. 12)"
            )
        self._dims = actual


# ----------------------------------------------------------------------------- text embedder
class HfTextEmbedder(_HfBase):
    """Sentence embedder for ``text_embed`` (multilingual models, E5 prefixes via ``extra``)."""

    def __init__(
        self,
        cfg: ProviderTaskConfig,
        *,
        task: str = "text_embed",
        device: DeviceChoice = DeviceChoice.AUTO,
    ) -> None:
        super().__init__(task, cfg, device)
        backend = extra_str(self._extra, "backend", "sentence_transformers")
        if backend not in ("sentence_transformers", "transformers"):
            raise ValueError(f"extra.backend must be sentence_transformers|transformers: {backend}")
        pooling = extra_str(self._extra, "pooling", "mean")
        if pooling not in ("mean", "cls"):
            raise ValueError(f"extra.pooling must be mean|cls, got {pooling!r}")
        self._backend: str = backend
        self._pooling: str = pooling
        self._query_prefix = extra_str(self._extra, "query_prefix", "") or ""
        self._document_prefix = extra_str(self._extra, "document_prefix", "") or ""
        self._batch_size = extra_int(self._extra, "batch_size", 32)
        max_len = self._extra.get("max_seq_length")
        self._max_seq_length: int | None = (
            None if max_len is None else extra_int(self._extra, "max_seq_length", 512)
        )
        self._st: Any = None
        self._tokenizer: Any = None
        self._model: Any = None

    def _wants_dims(self) -> bool:
        return True

    def _load(self, path: str, device: str) -> None:
        import_torch()  # sets PYTORCH_ENABLE_MPS_FALLBACK before any torch-backed import below
        if self._backend == "sentence_transformers":
            st_module: Any = import_module("sentence_transformers")
            st: Any = st_module.SentenceTransformer(path, device=device)
            if self._max_seq_length is not None:
                st.max_seq_length = self._max_seq_length
            dim_fn: Any = getattr(st, "get_embedding_dimension", None)
            if dim_fn is None:  # sentence-transformers < 6.3
                dim_fn = st.get_sentence_embedding_dimension
            self._check_dims(int(dim_fn()))
            self._st = st
            return
        transformers: Any = import_module("transformers")
        tokenizer: Any = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
        model: Any = transformers.AutoModel.from_pretrained(path, local_files_only=True)
        model = model.to(device).eval()
        self._check_dims(int(model.config.hidden_size))
        self._tokenizer, self._model = tokenizer, model

    def _release(self) -> None:
        self._st = None
        self._tokenizer = None
        self._model = None

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        _check_texts(texts)
        if role not in ("query", "document"):
            raise ValueError(f"role must be 'query' or 'document', got {role!r}")
        prefix = self._query_prefix if role == "query" else self._document_prefix
        with self._lock:
            self._ensure_loaded()
            dims = self._dims
            assert dims is not None
            out = np.zeros((len(texts), dims), dtype=np.float64)
            keep = [i for i, t in enumerate(texts) if t.strip()]
            if keep:
                rows = self._encode([prefix + texts[i] for i in keep])
                out[keep] = rows
        return _l2_rows(out)

    def _encode(self, texts: list[str]) -> NDArray[np.float64]:
        torch: Any = import_torch()
        if self._st is not None:
            with torch.inference_mode():
                emb: Any = self._st.encode(
                    texts,
                    batch_size=self._batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            return np.asarray(emb, dtype=np.float64)
        assert self._tokenizer is not None and self._model is not None
        chunks: list[NDArray[np.float64]] = []
        max_len = self._max_seq_length or 512
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            enc: Any = self._tokenizer(
                batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.inference_mode():
                hidden: Any = self._model(**enc).last_hidden_state  # shape: (B, L, D)
            if self._pooling == "cls":
                pooled: Any = hidden[:, 0]
            else:
                mask: Any = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            chunks.append(_to_numpy(pooled))
        return np.concatenate(chunks, axis=0)


# ----------------------------------------------------------------------------- image-text
class HfImageTextEmbedder(_HfBase):
    """SigLIP / SigLIP2 / CLIP joint embedder for ``video_embed`` (one row per frame)."""

    def __init__(
        self,
        cfg: ProviderTaskConfig,
        *,
        task: str = "video_embed",
        device: DeviceChoice = DeviceChoice.AUTO,
    ) -> None:
        super().__init__(task, cfg, device)
        self._batch_size = extra_int(self._extra, "batch_size", 16)
        self._query_prefix = extra_str(self._extra, "query_prefix", "") or ""
        self._document_prefix = extra_str(self._extra, "document_prefix", "") or ""
        self._text_max_length_cfg = (
            None
            if self._extra.get("text_max_length") is None
            else extra_int(self._extra, "text_max_length", 64)
        )
        padding = extra_str(self._extra, "text_padding", None)
        if padding not in (None, "max_length", "longest"):
            raise ValueError(f"extra.text_padding must be max_length|longest, got {padding!r}")
        self._text_padding_cfg: str | None = padding
        self._processor: Any = None
        self._model: Any = None
        self._text_kwargs: dict[str, Any] = {}

    def _wants_dims(self) -> bool:
        return True

    def _load(self, path: str, device: str) -> None:
        torch: Any = import_torch()
        transformers: Any = import_module("transformers")
        processor: Any = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
        model: Any = transformers.AutoModel.from_pretrained(path, local_files_only=True)
        model = model.to(device).eval()
        model_type = str(model.config.model_type)
        if model_type in _SIGLIP_TYPES:
            # SigLIP was trained with fixed-length (64) padding: other paddings change the vector
            default_padding, default_len = "max_length", _SIGLIP_TEXT_LEN
        else:
            max_pos = int(getattr(model.config.text_config, "max_position_embeddings", 77))
            default_padding, default_len = "longest", max_pos
        self._text_kwargs = {
            "padding": self._text_padding_cfg or default_padding,
            "max_length": self._text_max_length_cfg or default_len,
            "truncation": True,
        }
        self._processor, self._model = processor, model
        probe = self._text_features(["probe"], torch)
        self._check_dims(int(probe.shape[1]))

    def _release(self) -> None:
        self._processor = None
        self._model = None

    def _text_features(self, texts: list[str], torch: Any) -> NDArray[np.float64]:
        enc: Any = self._processor(text=texts, return_tensors="pt", **self._text_kwargs)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.inference_mode():
            feats: Any = _pooled(self._model.get_text_features(**enc))
        return _to_numpy(feats)

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        _check_texts(texts)
        if role not in ("query", "document"):
            raise ValueError(f"role must be 'query' or 'document', got {role!r}")
        prefix = self._query_prefix if role == "query" else self._document_prefix
        with self._lock:
            self._ensure_loaded()
            torch: Any = import_torch()
            dims = self._dims
            assert dims is not None
            out = np.zeros((len(texts), dims), dtype=np.float64)
            keep = [i for i, t in enumerate(texts) if t.strip()]
            for start in range(0, len(keep), self._batch_size):
                idx = keep[start : start + self._batch_size]
                out[idx] = self._text_features([prefix + texts[i] for i in idx], torch)
        return _l2_rows(out)

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        for frame in frames:
            check_frame(frame)
        with self._lock:
            self._ensure_loaded()
            torch: Any = import_torch()
            dims = self._dims
            assert dims is not None
            out = np.zeros((len(frames), dims), dtype=np.float64)
            keep = [i for i, f in enumerate(frames) if f.any()]  # all-black frame -> zero row
            for start in range(0, len(keep), self._batch_size):
                idx = keep[start : start + self._batch_size]
                enc: Any = self._processor(images=[frames[i] for i in idx], return_tensors="pt")
                enc = {k: v.to(self._device) for k, v in enc.items()}
                with torch.inference_mode():
                    feats: Any = _pooled(self._model.get_image_features(**enc))
                out[idx] = _to_numpy(feats)
        return _l2_rows(out)


# ----------------------------------------------------------------------------- generator
_DTYPES: Final = frozenset({"auto", "float32", "float16", "bfloat16"})
_VLM_TASKS: Final = frozenset({"captioner"})


class HfGenerator(_HfBase, GenerativeMixin):
    """Small HF VLM (``image_text_to_text``) or causal LM for ``captioner`` / ``router_llm`` /
    ``judge``; greedy, deterministic, ``max_new_tokens`` bounded, ``timeout_sec`` honoured by a
    stopping criterion polled once per generated token (so it stops within one decode step)."""

    def __init__(
        self,
        cfg: ProviderTaskConfig,
        *,
        task: str,
        device: DeviceChoice = DeviceChoice.AUTO,
    ) -> None:
        super().__init__(task, cfg, device)
        default_class = "image_text_to_text" if task in _VLM_TASKS else "causal_lm"
        model_class = extra_str(self._extra, "model_class", default_class)
        if model_class not in ("causal_lm", "image_text_to_text"):
            raise ValueError(
                f"extra.model_class must be causal_lm|image_text_to_text: {model_class}"
            )
        self._model_class: str = model_class
        self._max_new_tokens = extra_int(self._extra, "max_new_tokens", 256)
        dtype = extra_str(self._extra, "dtype", "auto")
        if dtype not in _DTYPES:
            raise ValueError(f"extra.dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
        self._dtype: str = dtype
        self._processor: Any = None  # AutoProcessor (VLM) or AutoTokenizer (LLM)
        self._model: Any = None

    def _load(self, path: str, device: str) -> None:
        transformers: Any = import_module("transformers")
        torch: Any = import_torch()
        kwargs: dict[str, Any] = {"local_files_only": True}
        if self._dtype != "auto":
            kwargs["dtype"] = getattr(torch, self._dtype)
        else:
            kwargs["dtype"] = "auto"
        if self._model_class == "image_text_to_text":
            processor: Any = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
            model: Any = transformers.AutoModelForImageTextToText.from_pretrained(path, **kwargs)
        else:
            processor = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = transformers.AutoModelForCausalLM.from_pretrained(path, **kwargs)
        self._model = model.to(device).eval()
        self._processor = processor

    def _release(self) -> None:
        self._processor = None
        self._model = None

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:
        del json_schema  # no grammar-constrained decoding: the prompt carries the schema
        for frame in images:
            check_frame(frame)
        if images and self._model_class != "image_text_to_text":
            raise ValueError(
                f"{self._task}: images were given but model_class is {self._model_class!r}"
            )
        with self._lock:
            self._ensure_loaded()
            deadline = Deadline(timeout_sec)  # model loading does not count against the timeout
            torch: Any = import_torch()
            processor, model = self._processor, self._model
            if self._model_class == "image_text_to_text":
                content: list[dict[str, str]] = [{"type": "image"} for _ in images]
                content.append({"type": "text", "text": prompt})
                text: str = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                if images:
                    inputs: Any = processor(text=[text], images=[list(images)], return_tensors="pt")
                else:
                    inputs = processor(text=[text], return_tensors="pt")
                decoder: Any = processor
            else:
                text = processor.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                inputs = processor(
                    text,
                    return_tensors="pt",
                    add_special_tokens=False,
                    return_token_type_ids=False,  # BERT-style tokenizers would add them
                )
                decoder = processor
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            n_prompt = int(inputs["input_ids"].shape[1])
            timed_out = False

            def _deadline_stop(input_ids: Any, scores: Any, **_: Any) -> Any:
                nonlocal timed_out
                if deadline.expired():
                    timed_out = True
                return torch.full(
                    (input_ids.shape[0],), timed_out, dtype=torch.bool, device=input_ids.device
                )

            transformers: Any = import_module("transformers")
            criteria: Any = transformers.StoppingCriteriaList([_deadline_stop])
            with torch.inference_mode():
                generated: Any = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=self._max_new_tokens,
                    stopping_criteria=criteria,
                )
            if timed_out:
                raise ProviderUnavailableError(
                    f"{self._model_id}: generation exceeded timeout_sec={timeout_sec}"
                )
            decoded: Any = decoder.batch_decode(generated[:, n_prompt:], skip_special_tokens=True)
            return str(decoded[0])
