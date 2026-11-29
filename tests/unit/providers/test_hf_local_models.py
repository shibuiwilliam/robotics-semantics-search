"""hf_local against REAL cached weights (``@pytest.mark.models``; skipped when weights are absent).

Heavy: run under ``uv run python scripts/heavy_lock.py -- uv run pytest -m models ...`` with
``ROBOSEARCH_WORKERS=2``. One model is in memory at a time (each test closes its provider).
Offline is forced by ``tests/conftest.py`` (``HF_HUB_OFFLINE=1``) and the network guard.
"""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest
from numpy.typing import NDArray

from robosearch.providers.base import CaptionRequest, PhysicsFacts
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.schemas.errors import ProviderUnavailableError, StructuredOutputError
from robosearch.settings import DeviceChoice, ProviderTaskConfig
from tests.unit.providers.local_support import local_cfg, require_cached

pytestmark = pytest.mark.models

MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "c9745ed1d9f207416be6d2e6f8de32d1f16199bf")
E5_SMALL = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
E5_BASE = ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a")
PARA_ML = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
)
SIGLIP = ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed")
SIGLIP2 = ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")
SMOLVLM = ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "7b375e1b73b11138ff12fe22c8f2822d8fe03467")

JA = "ロボットアームがブロックをつかんで持ち上げる"
EN_SAME = "the robot arm grasps a block and lifts it"
EN_OTHER = "bananas are yellow and grow in warm climates"
RSS_TOLERANCE_MB = 300  # allocator caches and lazy imports make RSS noisy; a leak is >> this


def _cfg(spec: tuple[str, str], *, dims: int | None, **extra: Any) -> ProviderTaskConfig:
    return local_cfg("hf_local", spec[0], revision=spec[1], dims=dims, extra=extra)


def _text(spec: tuple[str, str], dims: int, **extra: Any) -> HfTextEmbedder:
    return HfTextEmbedder(_cfg(spec, dims=dims, **extra), device=DeviceChoice.AUTO)


def _check_embeddings(out: NDArray[np.float32], n: int, dims: int) -> None:
    assert out.shape == (n, dims) and out.dtype == np.float32
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize(
    ("spec", "dims", "extra"),
    [
        pytest.param(
            E5_SMALL,
            384,
            {"query_prefix": "query: ", "document_prefix": "passage: "},
            marks=require_cached(*E5_SMALL),
            id="e5-small",
        ),
        pytest.param(PARA_ML, 384, {}, marks=require_cached(*PARA_ML), id="paraphrase-ml-minilm"),
        pytest.param(
            E5_BASE,
            768,
            {"query_prefix": "query: ", "document_prefix": "passage: "},
            marks=require_cached(*E5_BASE),
            id="e5-base",
        ),
    ],
)
def test_multilingual_text_embedder(
    spec: tuple[str, str], dims: int, extra: dict[str, Any]
) -> None:
    with _text(spec, dims, **extra) as emb:
        assert emb.info.dims == dims and emb.info.revision == spec[1]
        role = "query"
        out = emb.embed_texts([JA, EN_SAME, EN_OTHER, ""], role=role)
        _check_embeddings(out[:3], 3, dims)
        assert not out[3].any()  # blank input: zero row
        # a sanity check, not a benchmark: same meaning (JA vs EN) beats unrelated text
        assert float(out[0] @ out[1]) > float(out[0] @ out[2])
        np.testing.assert_allclose(
            emb.embed_texts([JA, EN_SAME, EN_OTHER], role=role), out[:3], atol=1e-5
        )
        if extra:
            document = emb.embed_texts([EN_SAME], role="document")
            assert float(document[0] @ out[1]) < 0.9999  # E5 prefixes: roles differ
        assert emb.device in ("mps", "cpu", "cuda")
        assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


@require_cached(*MINILM)
def test_transformers_backend_matches_sentence_transformers() -> None:
    texts = ["robot grasps a cube", "force spike then slip", "x"]
    with _text(MINILM, 384) as st_emb:
        reference = st_emb.embed_texts(texts)
    with _text(MINILM, 384, backend="transformers", pooling="mean", batch_size=2) as emb:
        out = emb.embed_texts(texts)
    _check_embeddings(out, 3, 384)
    cosines = np.sum(out * reference, axis=1)
    assert (cosines > 0.999).all(), cosines


@require_cached(*MINILM)
def test_dims_mismatch_with_real_model_is_a_hard_error() -> None:
    with _text(MINILM, 999) as emb, pytest.raises(Exception, match="dims"):
        emb.embed_texts(["a"])


@require_cached(*MINILM)
def test_close_releases_memory_across_three_load_cycles() -> None:
    """RSS (and MPS allocations) must not grow across load/close cycles beyond a tolerance."""
    process = psutil.Process()
    rss_mb: list[float] = []
    for _ in range(3):
        emb = _text(MINILM, 384)
        emb.embed_texts(["warm up the model"] * 8)
        emb.close()
        del emb
        gc.collect()
        rss_mb.append(process.memory_info().rss / 2**20)
        torch: Any = __import__("torch")
        if torch.backends.mps.is_available():
            assert torch.mps.current_allocated_memory() < 64 * 2**20
    # cycle 1 pays one-time costs (imports, kernels); cycles 2-3 must stay flat within tolerance
    assert rss_mb[2] - rss_mb[0] < RSS_TOLERANCE_MB, rss_mb


def test_missing_model_raises_a_clear_error_without_network() -> None:
    emb = HfTextEmbedder(
        local_cfg("hf_local", "robosearch/not-a-real-model", revision="deadbeef", dims=4),
        device=DeviceChoice.CPU,
    )
    with pytest.raises(ProviderUnavailableError, match=r"robosearch/not-a-real-model@deadbeef"):
        emb.embed_texts(["a"])


# ----------------------------------------------------------------------------- image-text
def _frames() -> list[NDArray[np.uint8]]:
    rng = np.random.default_rng(0)
    red = np.zeros((240, 320, 3), dtype=np.uint8)
    red[..., 0] = 220
    noise = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    return [red, noise, np.zeros((240, 320, 3), dtype=np.uint8)]


@pytest.mark.parametrize(
    ("spec", "dims"),
    [
        pytest.param(SIGLIP2, 768, marks=require_cached(*SIGLIP2), id="siglip2"),
        pytest.param(SIGLIP, 768, marks=require_cached(*SIGLIP), id="siglip"),
    ],
)
def test_image_text_embedder(spec: tuple[str, str], dims: int) -> None:
    cfg = _cfg(spec, dims=dims, batch_size=2)
    with HfImageTextEmbedder(cfg, device=DeviceChoice.AUTO) as emb:
        assert emb.info.dims == dims
        frames = _frames()
        images = emb.embed_images(frames)
        _check_embeddings(images[:2], 2, dims)
        assert images.shape == (3, dims) and not images[2].any()  # all-black frame: zero row
        np.testing.assert_allclose(emb.embed_images(frames), images, atol=1e-5)
        texts = emb.embed_texts(["a red image", "a photo of a cat", ""], role="query")
        _check_embeddings(texts[:2], 2, dims)
        assert not texts[2].any()
        # both modalities share a space: dot products are bounded cosines
        assert np.abs(images[:2] @ texts[:2].T).max() <= 1.0 + 1e-5
        np.testing.assert_allclose(
            emb.embed_texts(["a red image"], role="query"), texts[:1], atol=1e-5
        )


# ----------------------------------------------------------------------------- generator
def _tiny_causal_lm(tmp_path: Path) -> str:
    """A random-weight 2-layer Llama + the MiniLM tokenizer with a chat template (no download)."""
    transformers: Any = __import__("transformers")
    tok: Any = transformers.AutoTokenizer.from_pretrained(MINILM[0], revision=MINILM[1])
    tok.chat_template = (
        "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    config: Any = transformers.LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
    )
    torch: Any = __import__("torch")
    torch.manual_seed(0)
    model: Any = transformers.LlamaForCausalLM(config)
    target = tmp_path / "tiny-llama"
    model.save_pretrained(target)
    tok.save_pretrained(target)
    return str(target)


@require_cached(*MINILM)
def test_generator_pipeline_on_a_tiny_random_causal_lm(tmp_path: Path) -> None:
    from pydantic import BaseModel

    class Out(BaseModel):
        lexical_query: str

    path = _tiny_causal_lm(tmp_path)
    cfg = local_cfg("hf_local", path, revision=None, extra={"max_new_tokens": 12})
    with HfGenerator(cfg, task="router_llm", device=DeviceChoice.AUTO) as gen:
        first = gen._complete("hello robot", [], json_schema=None, timeout_sec=60)  # pyright: ignore[reportPrivateUsage]
        second = gen._complete("hello robot", [], json_schema=None, timeout_sec=60)  # pyright: ignore[reportPrivateUsage]
        assert first == second  # greedy decoding is deterministic
        with pytest.raises(StructuredOutputError) as err:  # random weights never emit valid JSON
            gen.generate_json("parse", Out, max_retries=1)
        assert err.value.attempts == 2
        with pytest.raises(ProviderUnavailableError, match="timeout_sec"):
            gen._complete("hello robot", [], json_schema=None, timeout_sec=1e-9)  # pyright: ignore[reportPrivateUsage]


def _smolvlm_missing_deps() -> str | None:
    missing = [m for m in ("torchvision", "num2words") if importlib.util.find_spec(m) is None]
    return ", ".join(missing) or None


@require_cached(*SMOLVLM)
@pytest.mark.skipif(
    _smolvlm_missing_deps() is not None,
    reason=f"SmolVLM2 processor needs {_smolvlm_missing_deps()} (not in the ml-local extra)",
)
def test_smolvlm2_captioner() -> None:
    cfg = _cfg(SMOLVLM, dims=None, max_new_tokens=24)
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)
    frames = _frames()[:2]
    request = CaptionRequest(frames=tuple(frames), timestamps_sec=(0.0, 1.0), facts=facts)
    with HfGenerator(cfg, task="captioner", device=DeviceChoice.AUTO) as gen:
        first = gen.caption(request, timeout_sec=120)
        assert first.text.strip() and first.model.revision == SMOLVLM[1]
        assert gen.caption(request, timeout_sec=120).text == first.text
        with pytest.raises(ProviderUnavailableError, match="timeout_sec"):
            gen.caption(request, timeout_sec=1e-9)
