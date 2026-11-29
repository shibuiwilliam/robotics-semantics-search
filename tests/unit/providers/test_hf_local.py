"""hf_local providers against fake torch / transformers / sentence-transformers modules.

Hermetic and fast: no model is loaded and no network is touched (real-model checks live in
``test_hf_local_models.py`` under the ``models`` marker).
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers import hf_local
from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    ImageTextEmbedder,
    Judge,
    PhysicsFacts,
    StructuredLLM,
    TextEmbedder,
)
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import DeviceChoice
from tests.unit.providers.local_support import (
    SHA,
    install_fake_module,
    local_cfg,
    no_context,
    patch_resolver,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
DIMS = 8


# ----------------------------------------------------------------------------- fakes
class FakeTensor:
    device = "cpu"

    def __init__(self, arr: Any) -> None:
        self.arr = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.arr.shape)

    def to(self, device: object) -> FakeTensor:
        del device
        return self

    def detach(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> NDArray[Any]:
        return self.arr

    def __getitem__(self, idx: Any) -> FakeTensor:
        return FakeTensor(self.arr[idx])


def _vec(text: str, dims: int = DIMS) -> NDArray[np.float32]:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
    return np.random.default_rng(seed).standard_normal(dims).astype(np.float32) * 3.0


class FakeMps:
    empty_calls = 0

    @staticmethod
    def empty_cache() -> None:
        FakeMps.empty_calls += 1


def _full(shape: Any, value: Any, dtype: object, device: object) -> FakeTensor:
    del dtype, device
    return FakeTensor(np.full(shape, value))


def install_torch(monkeypatch: pytest.MonkeyPatch, *, mps: bool = False) -> types.ModuleType:
    FakeMps.empty_calls = 0
    return install_fake_module(
        monkeypatch,
        "torch",
        inference_mode=no_context,
        mps=FakeMps,
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        bool="bool",
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        full=_full,
    )


class FakeSentenceTransformer:
    instances: ClassVar[list[FakeSentenceTransformer]] = []
    out_dims = DIMS
    nan_for: str | None = None

    def __init__(self, path: str, device: str | None = None) -> None:
        self.path, self.device = path, device
        self.max_seq_length = 0
        self.encoded: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []
        FakeSentenceTransformer.instances.append(self)

    def get_embedding_dimension(self) -> int:
        return self.out_dims

    def encode(self, texts: list[str], **kw: Any) -> NDArray[np.float32]:
        self.encoded.append(list(texts))
        self.kwargs.append(kw)
        rows = np.stack([_vec(t, self.out_dims) for t in texts])
        if self.nan_for is not None:
            for i, t in enumerate(texts):
                if self.nan_for in t:
                    rows[i, 0] = np.nan
        return rows


@pytest.fixture
def st(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """Fake torch + sentence-transformers + snapshot resolver; returns resolver call log."""
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    install_torch(monkeypatch)
    FakeSentenceTransformer.instances = []
    FakeSentenceTransformer.out_dims = DIMS
    FakeSentenceTransformer.nan_for = None
    install_fake_module(
        monkeypatch, "sentence_transformers", SentenceTransformer=FakeSentenceTransformer
    )
    calls: list[tuple[str, str | None]] = []

    def resolve(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        assert allow_download is False
        calls.append((model, revision))
        return f"/snap/{model}"

    monkeypatch.setattr(hf_local, "resolve_local_snapshot", resolve)
    return calls


def _embedder(**extra: Any) -> HfTextEmbedder:
    dims = extra.pop("dims", DIMS)
    return HfTextEmbedder(
        local_cfg("hf_local", "org/e5", dims=dims, extra=extra), device=DeviceChoice.CPU
    )


# ----------------------------------------------------------------------------- import hygiene
def test_importing_factory_does_not_import_model_sdks() -> None:
    code = (
        "import sys\n"
        "import robosearch.providers.factory, robosearch.providers.hf_local\n"
        "import robosearch.providers.mlx_local, robosearch.providers.ollama\n"
        "bad = [m for m in ('torch','transformers','sentence_transformers','mlx','mlx_lm',"
        "'mlx_vlm') if m in sys.modules]\n"
        "print(bad)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=ROOT,
        timeout=60,
    )
    assert proc.stdout.strip() == "[]"


# ----------------------------------------------------------------------------- text embedder
def test_text_embedder_protocol_and_info(st: list[tuple[str, str | None]]) -> None:
    emb = _embedder()
    assert isinstance(emb, TextEmbedder)
    info = emb.info
    assert (info.provider, info.model, info.revision, info.dims) == (
        "hf_local",
        "org/e5",
        SHA,
        DIMS,
    )
    assert info.task == "text_embed" and info.tier.value == "local"
    assert FakeSentenceTransformer.instances == []  # lazy: info with configured dims loads nothing


def test_loads_lazily_once_with_pinned_revision_and_sets_mps_fallback(
    st: list[tuple[str, str | None]],
) -> None:
    emb = _embedder()
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
    emb.embed_texts(["a"])
    emb.embed_texts(["b"])
    assert st == [("org/e5", SHA)]
    assert len(FakeSentenceTransformer.instances) == 1
    inst = FakeSentenceTransformer.instances[0]
    assert inst.path == "/snap/org/e5" and inst.device == "cpu"
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    assert emb.device == "cpu"


def test_existing_mps_fallback_value_is_not_overridden(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    _embedder().embed_texts(["a"])
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


def test_embeddings_are_float32_l2_normalised_and_deterministic(
    st: list[tuple[str, str | None]],
) -> None:
    emb = _embedder(batch_size=4, max_seq_length=64)
    out = emb.embed_texts(["robot grasp", "ロボットが掴む", "x"])
    assert out.shape == (3, DIMS) and out.dtype == np.float32 and out.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(out, emb.embed_texts(["robot grasp", "ロボットが掴む", "x"]))
    inst = FakeSentenceTransformer.instances[0]
    assert inst.max_seq_length == 64
    assert inst.kwargs[0]["batch_size"] == 4 and inst.kwargs[0]["normalize_embeddings"] is False
    assert inst.kwargs[0]["show_progress_bar"] is False


def test_roles_apply_prefixes_and_differ(st: list[tuple[str, str | None]]) -> None:
    emb = _embedder(query_prefix="query: ", document_prefix="passage: ")
    q = emb.embed_texts(["hello"], role="query")
    d = emb.embed_texts(["hello"])  # default role is document
    inst = FakeSentenceTransformer.instances[0]
    assert inst.encoded == [["query: hello"], ["passage: hello"]]
    assert not np.allclose(q, d)
    with pytest.raises(ValueError, match="role"):
        emb.embed_texts(["x"], role="doc")  # pyright: ignore[reportArgumentType]


def test_no_prefix_models_ignore_role(st: list[tuple[str, str | None]]) -> None:
    emb = _embedder()
    np.testing.assert_array_equal(
        emb.embed_texts(["hello"], role="query"), emb.embed_texts(["hello"], role="document")
    )


def test_blank_texts_give_zero_rows_and_are_not_sent_to_the_model(
    st: list[tuple[str, str | None]],
) -> None:
    emb = _embedder(query_prefix="query: ")
    out = emb.embed_texts(["", "real", "  \n\t"], role="query")
    assert not out[0].any() and not out[2].any() and out[1].any()
    assert FakeSentenceTransformer.instances[0].encoded == [["query: real"]]
    only_blank = emb.embed_texts([""])
    assert only_blank.shape == (1, DIMS) and not only_blank.any()
    assert len(FakeSentenceTransformer.instances[0].encoded) == 1  # no model call for all-blank


def test_empty_input_returns_zero_by_dims(st: list[tuple[str, str | None]]) -> None:
    out = _embedder().embed_texts([])
    assert out.shape == (0, DIMS) and out.dtype == np.float32


def test_non_finite_model_output_becomes_zero_row_never_nan(
    st: list[tuple[str, str | None]],
) -> None:
    FakeSentenceTransformer.nan_for = "poison"
    out = _embedder().embed_texts(["fine", "poison"])
    assert np.isfinite(out).all() and out[0].any() and not out[1].any()


def test_single_string_is_rejected(st: list[tuple[str, str | None]]) -> None:
    with pytest.raises(TypeError, match="not a single str"):
        _embedder().embed_texts("hello")  # pyright: ignore[reportArgumentType]


def test_dims_mismatch_is_a_hard_error(st: list[tuple[str, str | None]]) -> None:
    emb = _embedder(dims=DIMS + 1)
    with pytest.raises(ProviderError, match="dims"):
        emb.embed_texts(["a"])


def test_unconfigured_dims_are_discovered_from_the_model(st: list[tuple[str, str | None]]) -> None:
    FakeSentenceTransformer.out_dims = 5
    emb = _embedder(dims=None)
    assert emb.info.dims == 5
    assert emb.embed_texts(["a"]).shape == (1, 5)
    assert len(FakeSentenceTransformer.instances) == 1


def test_old_sentence_transformers_dimension_method(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Old(FakeSentenceTransformer):
        get_embedding_dimension = None  # type: ignore[assignment]

        def get_sentence_embedding_dimension(self) -> int:
            return DIMS

    install_fake_module(monkeypatch, "sentence_transformers", SentenceTransformer=Old)
    assert _embedder().embed_texts(["a"]).shape == (1, DIMS)


def test_missing_model_error_propagates_without_network(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        raise ProviderUnavailableError(f"model {model}@{revision} is not in the local cache")

    monkeypatch.setattr(hf_local, "resolve_local_snapshot", missing)
    with pytest.raises(ProviderUnavailableError, match=f"org/e5@{SHA}"):
        _embedder().embed_texts(["a"])
    assert FakeSentenceTransformer.instances == []


def test_allow_download_is_forwarded_only_when_configured(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []

    def resolve(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        seen.append(allow_download)
        return "/snap"

    monkeypatch.setattr(hf_local, "resolve_local_snapshot", resolve)
    _embedder(allow_download=True).embed_texts(["a"])
    assert seen == [True]


def test_load_failure_is_wrapped_and_names_the_model(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(path: str, device: str | None = None) -> None:
        raise OSError("corrupt weights")

    install_fake_module(monkeypatch, "sentence_transformers", SentenceTransformer=boom)
    with pytest.raises(ProviderUnavailableError, match=r"org/e5@.*corrupt weights"):
        _embedder().embed_texts(["a"])


def test_close_is_idempotent_frees_model_and_blocks_reuse(
    st: list[tuple[str, str | None]],
) -> None:
    with _embedder() as emb:
        emb.embed_texts(["a"])
        assert emb._st is not None
    assert emb._st is None
    emb.close()
    with pytest.raises(ProviderUnavailableError, match="closed"):
        emb.embed_texts(["a"])


def test_close_clears_the_mps_cache(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    install_torch(monkeypatch, mps=True)
    emb = HfTextEmbedder(local_cfg("hf_local", "org/e5", dims=DIMS), device=DeviceChoice.MPS)
    emb.embed_texts(["a"])
    assert emb.device == "mps"
    emb.close()
    assert FakeMps.empty_calls == 1
    emb.close()
    assert FakeMps.empty_calls == 1


def test_close_before_load_does_not_touch_torch(
    st: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    _embedder().close()


def test_concurrent_calls_are_serialised(st: list[tuple[str, str | None]]) -> None:
    emb = _embedder()
    texts = [f"text {i}" for i in range(16)]
    expected = emb.embed_texts(texts)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(emb.embed_texts, texts) for _ in range(16)]
        results = [f.result() for f in futures]
    for out in results:
        np.testing.assert_array_equal(out, expected)
    assert len(FakeSentenceTransformer.instances) == 1


def test_bad_extra_values_fail_at_construction(st: list[tuple[str, str | None]]) -> None:
    for extra in (
        {"backend": "onnx"},
        {"pooling": "max"},
        {"batch_size": 0},
        {"allow_download": 1},
    ):
        with pytest.raises(ValueError):
            _embedder(**extra)


def test_wrong_tier_or_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="hf_local requires"):
        HfTextEmbedder(local_cfg("ollama", "m", revision=None), device=DeviceChoice.CPU)


# ----------------------------------------------------------------------------- image-text
class FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kw: Any) -> dict[str, FakeTensor]:
        self.calls.append(kw)
        if "images" in kw:
            frames = kw["images"]
            return {"pixel_values": FakeTensor(np.stack([f.mean(axis=(0, 1)) for f in frames]))}
        n = len(kw["text"])
        return {
            "input_ids": FakeTensor(np.array([[sum(map(ord, t)) % 97] for t in kw["text"]])[:n])
        }


class FakeClipLike:
    """Fake joint model: image/text features are fixed projections of the fake inputs."""

    def __init__(self, model_type: str, *, wrap: bool) -> None:
        self.config = types.SimpleNamespace(
            model_type=model_type,
            text_config=types.SimpleNamespace(max_position_embeddings=77),
        )
        self.wrap = wrap
        self.image_batches: list[int] = []

    def to(self, device: object) -> FakeClipLike:
        del device
        return self

    def eval(self) -> FakeClipLike:
        return self

    def _out(self, arr: NDArray[Any]) -> Any:
        tensor = FakeTensor(arr)
        return types.SimpleNamespace(pooler_output=tensor) if self.wrap else tensor

    def get_text_features(self, input_ids: FakeTensor) -> Any:
        ids = input_ids.arr[:, 0].astype(np.float64)
        return self._out(np.stack([_vec(f"t{int(i)}", DIMS) for i in ids]))

    def get_image_features(self, pixel_values: FakeTensor) -> Any:
        self.image_batches.append(pixel_values.shape[0])
        return self._out(np.stack([_vec(f"i{p.sum():.3f}", DIMS) for p in pixel_values.arr]))


def _joint(
    monkeypatch: pytest.MonkeyPatch, model_type: str = "siglip2", *, wrap: bool = True, **extra: Any
) -> tuple[HfImageTextEmbedder, FakeProcessor, FakeClipLike]:
    install_torch(monkeypatch)
    proc, model = FakeProcessor(), FakeClipLike(model_type, wrap=wrap)
    auto_processor = FakeAuto(proc)
    auto_model = FakeAuto(model)
    install_fake_module(
        monkeypatch, "transformers", AutoProcessor=auto_processor, AutoModel=auto_model
    )
    patch_resolver(monkeypatch, hf_local)
    emb = HfImageTextEmbedder(
        local_cfg("hf_local", "google/siglip2", extra=extra), device=DeviceChoice.CPU
    )
    return emb, proc, model


def _frame(value: int = 7, h: int = 6, w: int = 9) -> NDArray[np.uint8]:
    return np.full((h, w, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("wrap", [True, False])
def test_image_text_embedder_handles_v4_and_v5_feature_outputs(
    monkeypatch: pytest.MonkeyPatch, wrap: bool
) -> None:
    emb, _, _ = _joint(monkeypatch, wrap=wrap)
    assert isinstance(emb, ImageTextEmbedder)
    assert emb.info.dims == DIMS  # discovered by the load-time probe
    imgs = emb.embed_images([_frame(10), _frame(20)])
    txt = emb.embed_texts(["a robot", "a cube"], role="query")
    for out, n in ((imgs, 2), (txt, 2)):
        assert out.shape == (n, DIMS) and out.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_siglip_text_uses_fixed_max_length_padding_and_clip_uses_longest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emb, proc, _ = _joint(monkeypatch, "siglip2")
    emb.embed_texts(["x"])
    assert proc.calls[-1]["padding"] == "max_length" and proc.calls[-1]["max_length"] == 64
    emb2, proc2, _ = _joint(monkeypatch, "clip")
    emb2.embed_texts(["x"])
    assert proc2.calls[-1]["padding"] == "longest" and proc2.calls[-1]["max_length"] == 77
    emb3, proc3, _ = _joint(monkeypatch, "clip", text_padding="max_length", text_max_length=32)
    emb3.embed_texts(["x"])
    assert proc3.calls[-1]["padding"] == "max_length" and proc3.calls[-1]["max_length"] == 32


def test_all_black_frame_is_a_zero_row_and_never_reaches_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emb, _, model = _joint(monkeypatch, batch_size=2)
    out = emb.embed_images([_frame(0), _frame(5), _frame(0), _frame(6), _frame(7)])
    assert not out[0].any() and not out[2].any()
    assert out[1].any() and out[3].any() and out[4].any()
    assert model.image_batches == [2, 1]  # 3 non-black frames, batch_size 2
    empty = emb.embed_images([])
    assert empty.shape == (0, DIMS)


def test_image_text_blank_text_and_bad_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    emb, _, _ = _joint(monkeypatch)
    out = emb.embed_texts(["", "ok"])
    assert not out[0].any() and out[1].any()
    with pytest.raises(ValueError, match="uint8"):
        emb.embed_images([np.zeros((4, 4, 3), dtype=np.float32)])  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="H, W, 3"):
        emb.embed_images([np.zeros((4, 4), dtype=np.uint8)])  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError):
        emb.embed_texts("a robot")  # pyright: ignore[reportArgumentType]


def test_image_text_dims_mismatch_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    emb, _, _ = _joint(monkeypatch)
    emb._cfg_dims = DIMS + 3
    with pytest.raises(ProviderError, match="dims"):
        emb.embed_texts(["a"])
    emb2, _, _ = _joint(monkeypatch)
    emb2.embed_texts(["a"])
    emb2.close()
    assert emb2._model is None and emb2._processor is None
    with pytest.raises(ProviderUnavailableError, match="closed"):
        emb2.embed_images([_frame(3)])


# ----------------------------------------------------------------------------- generator
class FakeChatProcessor:
    def __init__(self, reply: str = "a caption") -> None:
        self.reply = reply
        self.chat: list[Any] = []
        self.calls: list[dict[str, Any]] = []
        self.decoded_shapes: list[tuple[int, ...]] = []

    def apply_chat_template(self, messages: Any, **kw: Any) -> str:
        self.chat.append((messages, kw))
        return "<chat>"

    def __call__(self, *args: Any, **kw: Any) -> dict[str, FakeTensor]:
        self.calls.append({"args": args, **kw})
        return {"input_ids": FakeTensor(np.arange(5)[None, :]), "mask": FakeTensor(np.ones((1, 5)))}

    def batch_decode(self, ids: FakeTensor, **kw: Any) -> list[str]:
        assert kw == {"skip_special_tokens": True}
        self.decoded_shapes.append(ids.shape)
        return [self.reply]


class FakeLm:
    def __init__(self, *, new_tokens: int = 3) -> None:
        self.new_tokens = new_tokens
        self.kwargs: dict[str, Any] = {}
        self.device: object = None

    def to(self, device: object) -> FakeLm:
        self.device = device
        return self

    def eval(self) -> FakeLm:
        return self

    def generate(self, **kw: Any) -> FakeTensor:
        self.kwargs = kw
        criteria: Callable[[FakeTensor, None], FakeTensor] = kw["stopping_criteria"]
        produced = 0
        ids = kw["input_ids"]
        for _ in range(self.new_tokens):
            produced += 1
            if bool(criteria(ids, None).arr.any()):
                break
        return FakeTensor(np.arange(5 + produced)[None, :])


class FakeAuto:
    def __init__(self, obj: Any) -> None:
        self.obj = obj
        self.kwargs: dict[str, Any] = {}

    def from_pretrained(self, path: str, **kw: Any) -> Any:
        self.kwargs = {"path": path, **kw}
        return self.obj


class StoppingList(list[Callable[[FakeTensor, None], FakeTensor]]):
    def __call__(self, ids: FakeTensor, scores: None) -> FakeTensor:
        flags = np.zeros(ids.shape[0], dtype=bool)
        for crit in self:
            flags |= crit(ids, scores).arr.astype(bool)
        return FakeTensor(flags)


def _generator(
    monkeypatch: pytest.MonkeyPatch, task: str, *, reply: str = "a caption", **extra: Any
) -> tuple[HfGenerator, FakeChatProcessor, FakeLm, dict[str, FakeAuto]]:
    install_torch(monkeypatch)
    proc, lm = FakeChatProcessor(reply), FakeLm()
    autos = {
        "AutoProcessor": FakeAuto(proc),
        "AutoTokenizer": FakeAuto(proc),
        "AutoModelForImageTextToText": FakeAuto(lm),
        "AutoModelForCausalLM": FakeAuto(lm),
    }
    install_fake_module(monkeypatch, "transformers", StoppingCriteriaList=StoppingList, **autos)
    patch_resolver(monkeypatch, hf_local)
    gen = HfGenerator(
        local_cfg("hf_local", "org/vlm", extra=extra), task=task, device=DeviceChoice.CPU
    )
    return gen, proc, lm, autos


def _request() -> CaptionRequest:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=1.0, task_success=True)
    return CaptionRequest(frames=(_frame(1), _frame(2)), timestamps_sec=(0.0, 1.0), facts=facts)


def test_generator_protocols_and_info(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _, _, _ = _generator(monkeypatch, "captioner")
    assert isinstance(gen, Captioner) and isinstance(gen, StructuredLLM) and isinstance(gen, Judge)
    assert gen.info.task == "captioner" and gen.info.dims is None and gen.info.revision == SHA


def test_captioner_defaults_to_vlm_class_and_passes_images_greedily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen, proc, lm, autos = _generator(monkeypatch, "captioner", max_new_tokens=17)
    result = gen.caption(_request(), timeout_sec=30.0)
    assert result.text == "a caption"
    assert autos["AutoModelForImageTextToText"].kwargs["path"] == "/snap/org/vlm"
    assert autos["AutoModelForImageTextToText"].kwargs["local_files_only"] is True
    assert autos["AutoModelForCausalLM"].kwargs == {}  # never touched
    messages, kw = proc.chat[0]
    content = messages[0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]
    assert kw == {"add_generation_prompt": True, "tokenize": False}
    assert len(proc.calls[0]["images"][0]) == 2 and proc.calls[0]["text"] == ["<chat>"]
    assert lm.kwargs["do_sample"] is False and lm.kwargs["max_new_tokens"] == 17
    assert proc.decoded_shapes == [(1, 3)]  # only the new tokens are decoded


def test_router_llm_defaults_to_causal_lm_and_rejects_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen, proc, _, autos = _generator(
        monkeypatch, "router_llm", reply='{"lexical_query": "x"}', dtype="float32"
    )

    class Out(BaseModel):
        lexical_query: str

    assert gen.generate_json("p", Out).value.lexical_query == "x"
    assert autos["AutoModelForCausalLM"].kwargs["dtype"] == "float32"
    assert proc.chat[0][0][0]["content"].startswith("p")  # plain-text chat message
    assert proc.calls[0]["add_special_tokens"] is False
    assert proc.calls[0]["return_token_type_ids"] is False
    with pytest.raises(ValueError, match="model_class"):
        gen._complete("p", [_frame()], json_schema=None, timeout_sec=None)


def test_generator_timeout_stops_generation_and_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _, lm, _ = _generator(monkeypatch, "captioner")
    lm.new_tokens = 1000
    with pytest.raises(ProviderUnavailableError, match="timeout_sec"):
        gen.caption(_request(), timeout_sec=1e-9)


def test_generator_validates_extra_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    for extra in ({"model_class": "seq2seq"}, {"dtype": "int8"}, {"max_new_tokens": 0}):
        with pytest.raises(ValueError):
            HfGenerator(
                local_cfg("hf_local", extra=extra), task="router_llm", device=DeviceChoice.CPU
            )
    gen, _, _, _ = _generator(monkeypatch, "captioner")
    gen.caption(_request())
    gen.close()
    gen.close()
    with pytest.raises(ProviderUnavailableError, match="closed"):
        gen.caption(_request())


def test_generator_load_failure_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _, _, autos = _generator(monkeypatch, "captioner")

    def boom(path: str, **kw: Any) -> None:
        raise ImportError("SmolVLMVideoProcessor requires the Torchvision library")

    autos["AutoProcessor"].from_pretrained = boom  # type: ignore[method-assign]
    with pytest.raises(ProviderUnavailableError, match="Torchvision"):
        gen.caption(_request())


def test_threading_lock_is_reentrant_for_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _, _, _ = _generator(monkeypatch, "captioner")
    results: list[str] = []
    threads = [
        threading.Thread(target=lambda: results.append(gen.caption(_request()).text))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["a caption"] * 4


def test_uncached_model_with_the_real_resolver_names_model_and_revision_offline() -> None:
    """No fakes: the real huggingface_hub cache lookup fails cleanly (hermetic, no network)."""
    emb = HfTextEmbedder(
        local_cfg("hf_local", "robosearch/not-a-real-model", revision="deadbeef", dims=4),
        device=DeviceChoice.CPU,
    )
    with pytest.raises(ProviderUnavailableError, match=r"robosearch/not-a-real-model@deadbeef"):
        emb.embed_texts(["a"])
