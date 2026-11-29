"""mlx_local providers against fake ``mlx.core`` / ``mlx_lm`` / ``mlx_vlm`` modules (hermetic)."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers import mlx_local
from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    Judge,
    PhysicsFacts,
    StructuredLLM,
    StructuredOutputError,
    TextEmbedder,
)
from robosearch.providers.mlx_local import MlxGenerator, MlxTextEmbedder
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from tests.unit.providers.local_support import SHA, install_fake_module, local_cfg, patch_resolver

pytestmark = pytest.mark.unit

DIMS = 6


class Out(BaseModel):
    lexical_query: str


class FakeArray:
    def __init__(self, arr: Any) -> None:
        self.arr = np.asarray(arr)

    def __getitem__(self, idx: Any) -> FakeArray:
        return FakeArray(self.arr[idx])

    def mean(self, axis: int) -> FakeArray:
        return FakeArray(self.arr.mean(axis=axis))

    def astype(self, dtype: Any) -> FakeArray:
        return FakeArray(self.arr.astype(dtype))

    def __array__(self, dtype: Any = None, copy: Any = None) -> NDArray[Any]:
        del copy
        return self.arr.astype(dtype) if dtype is not None else self.arr


class Recorder:
    """Shared record of what the fake MLX modules saw."""

    def __init__(self) -> None:
        self.threads: dict[str, int] = {}
        self.cache_cleared = 0
        self.loaded: list[str] = []
        self.prompts: list[str] = []
        self.vlm_calls: list[dict[str, Any]] = []
        self.png_files_during: list[bool] = []
        self.png_dirs: list[Path] = []
        self.token_ids: list[list[int]] = []

    def note(self, what: str) -> None:
        self.threads[what] = threading.get_ident()


class FakeTokenizer:
    eos_token_id = 99

    def __init__(self, rec: Recorder) -> None:
        self.rec = rec

    def apply_chat_template(self, messages: Any, **kw: Any) -> str:
        assert kw == {"add_generation_prompt": True, "tokenize": False}
        return "<chat>" + messages[0]["content"]

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 50 for c in text]


class FakeBackbone:
    def __init__(self, rec: Recorder) -> None:
        self.rec = rec

    def __call__(self, ids: FakeArray) -> FakeArray:
        row = ids.arr[0]
        self.rec.token_ids.append([int(i) for i in row])
        hidden = np.stack([np.arange(DIMS, dtype=np.float32) * (1 + int(t)) for t in row])
        return FakeArray(hidden[None, :, :])  # shape: (1, L, D)


class FakeModel:
    def __init__(self, rec: Recorder) -> None:
        self.model = FakeBackbone(rec)
        self.config = {"fake": True}


def _mx_eval(x: object) -> None:
    del x


def install_mlx(
    monkeypatch: pytest.MonkeyPatch, *, words: tuple[str, ...] = ('{"lexical_query": "ok"}',)
) -> Recorder:
    rec = Recorder()

    def clear_cache() -> None:
        rec.cache_cleared += 1
        rec.note("clear")

    install_fake_module(monkeypatch, "mlx", __path__=[])
    install_fake_module(
        monkeypatch,
        "mlx.core",
        array=FakeArray,
        float32=np.float32,
        eval=_mx_eval,
        clear_cache=clear_cache,
    )

    def lm_load(path: str) -> tuple[FakeModel, FakeTokenizer]:
        rec.note("load")
        rec.loaded.append(path)
        return FakeModel(rec), FakeTokenizer(rec)

    def lm_stream(model: Any, tokenizer: Any, prompt: str, max_tokens: int) -> Iterator[Any]:
        rec.note("generate")
        rec.prompts.append(prompt)
        assert max_tokens > 0
        for word in words:
            yield type("R", (), {"text": word})()

    install_fake_module(monkeypatch, "mlx_lm", load=lm_load, stream_generate=lm_stream)

    def vlm_load(path: str) -> tuple[FakeModel, str]:
        rec.note("load")
        rec.loaded.append(path)
        return FakeModel(rec), "processor"

    def vlm_template(processor: Any, config: Any, prompt: str, num_images: int) -> str:
        assert processor == "processor" and config == {"fake": True}
        return f"<vlm n={num_images}>{prompt[:12]}"

    def vlm_stream(
        model: Any, processor: Any, prompt: str, image: list[str] | None, **kw: Any
    ) -> Iterator[Any]:
        rec.vlm_calls.append({"prompt": prompt, "image": image, **kw})
        if image:
            rec.png_files_during.append(all(Path(p).read_bytes()[:4] == b"\x89PNG" for p in image))
            rec.png_dirs.append(Path(image[0]).parent)
        for word in words:
            yield type("R", (), {"text": word})()

    install_fake_module(
        monkeypatch,
        "mlx_vlm",
        load=vlm_load,
        apply_chat_template=vlm_template,
        stream_generate=vlm_stream,
    )
    patch_resolver(monkeypatch, mlx_local)
    return rec


def _gen(task: str = "router_llm", **extra: Any) -> MlxGenerator:
    return MlxGenerator(local_cfg("mlx_local", "mlx/model", extra=extra), task=task)


def _frame(value: int = 3) -> NDArray[np.uint8]:
    return np.full((6, 8, 3), value, dtype=np.uint8)


def _request() -> CaptionRequest:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)
    return CaptionRequest(frames=(_frame(1), _frame(2)), timestamps_sec=(0.0, 0.5), facts=facts)


# ----------------------------------------------------------------------------- generator
def test_generator_protocols_info_and_lazy_load(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch)
    gen = _gen()
    assert isinstance(gen, StructuredLLM) and isinstance(gen, Captioner) and isinstance(gen, Judge)
    assert (gen.info.provider, gen.info.model, gen.info.revision) == ("mlx_local", "mlx/model", SHA)
    assert gen.info.dims is None and rec.loaded == []
    gen.close()
    assert rec.cache_cleared == 0  # never loaded: nothing to clear


def test_generate_json_runs_on_one_worker_thread_and_loads_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_mlx(monkeypatch)
    with _gen() as gen:
        assert gen.generate_json("parse", Out).value.lexical_query == "ok"
        assert gen.generate_json("parse again", Out).value.lexical_query == "ok"
    assert rec.loaded == ["/snap/mlx/model"]
    assert rec.threads["load"] == rec.threads["generate"] == rec.threads["clear"]
    assert rec.threads["load"] != threading.get_ident()
    assert "parse" in rec.prompts[0] and rec.prompts[0].startswith("<chat>")


def test_generate_json_streamed_pieces_are_joined_and_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_mlx(monkeypatch, words=("garbage ",))
    with _gen() as gen, pytest.raises(StructuredOutputError) as err:
        gen.generate_json("p", Out, max_retries=1)
    assert err.value.attempts == 2 and len(rec.prompts) == 2
    assert "previous answer was invalid" in rec.prompts[1]
    rec2 = install_mlx(monkeypatch, words=('{"lexical_', 'query": "joined"}'))
    with _gen() as gen:
        assert gen.generate_json("p", Out).value.lexical_query == "joined"
    assert rec2.prompts


def test_timeout_raises_unavailable_after_the_token_that_crossed_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_mlx(monkeypatch)
    with _gen() as gen, pytest.raises(ProviderUnavailableError, match="timeout_sec"):
        gen.generate_json("p", Out, timeout_sec=1e-9)


def test_images_rejected_for_text_only_model(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    with _gen("judge") as gen, pytest.raises(ValueError, match="model_class"):
        gen._complete("p", [_frame()], json_schema=None, timeout_sec=None)


def test_captioner_defaults_to_vlm_and_writes_then_removes_temp_pngs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_mlx(monkeypatch, words=("The arm ", "lifts."))
    with _gen("captioner", max_new_tokens=33) as gen:
        result = gen.caption(_request(), timeout_sec=30)
    assert result.text == "The arm lifts."
    call = rec.vlm_calls[0]
    assert call["prompt"].startswith("<vlm n=2>")
    assert call["max_tokens"] == 33 and call["temperature"] == 0.0 and len(call["image"]) == 2
    assert rec.png_files_during == [True]
    assert not rec.png_dirs[0].exists()  # temp frames are deleted after the call


def test_vlm_without_images_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch, words=('{"lexical_query": "v"}',))
    with _gen("router_llm", model_class="vlm") as gen:
        assert gen.generate_json("p", Out).value.lexical_query == "v"
    assert rec.vlm_calls[0]["image"] is None


def test_load_failure_is_wrapped_and_named(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)

    def boom(path: str) -> None:
        raise RuntimeError("bad safetensors")

    install_fake_module(monkeypatch, "mlx_lm", load=boom)
    with (
        _gen() as gen,
        pytest.raises(ProviderUnavailableError, match=r"mlx/model@.*bad safetensors"),
    ):
        gen.generate_json("p", Out)


def test_missing_cache_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)

    def missing(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        raise ProviderUnavailableError(f"model {model}@{revision} is not in the local cache")

    monkeypatch.setattr(mlx_local, "resolve_local_snapshot", missing)
    with _gen() as gen, pytest.raises(ProviderUnavailableError, match=f"mlx/model@{SHA}"):
        gen.generate_json("p", Out)


def test_close_clears_cache_blocks_reuse_and_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch)
    gen = _gen()
    gen.generate_json("p", Out)
    gen.close()
    gen.close()
    assert rec.cache_cleared == 1 and gen._model is None
    with pytest.raises(ProviderUnavailableError, match="closed"):
        gen.generate_json("p", Out)


def test_old_mlx_without_clear_cache_uses_metal_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    delattr(mx, "clear_cache")

    def metal_clear() -> None:
        rec.cache_cleared = 7

    mx.__dict__["metal"] = type("M", (), {"clear_cache": staticmethod(metal_clear)})
    gen = _gen()
    gen.generate_json("p", Out)
    gen.close()
    assert rec.cache_cleared == 7


def test_non_darwin_platform_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    monkeypatch.setattr(mlx_local.sys, "platform", "linux")
    with pytest.raises(ProviderUnavailableError, match="macOS"):
        _gen()
    with pytest.raises(ProviderUnavailableError, match="macOS"):
        MlxTextEmbedder(local_cfg("mlx_local", "mlx/model", dims=DIMS))


def test_generator_bad_config(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    bad: list[dict[str, Any]] = [
        {"model_class": "x"},
        {"max_new_tokens": 0},
        {"allow_download": "yes"},
    ]
    for extra in bad:
        with pytest.raises(ValueError):
            _gen(**extra)
    with pytest.raises(ValueError, match="mlx_local requires"):
        MlxGenerator(local_cfg("ollama"), task="router_llm")


# ----------------------------------------------------------------------------- text embedder
def _emb(**extra: Any) -> MlxTextEmbedder:
    dims = extra.pop("dims", DIMS)
    return MlxTextEmbedder(local_cfg("mlx_local", "mlx/emb", dims=dims, extra=extra))


def test_text_embedder_protocol_pooling_and_normalisation(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    with _emb() as emb:
        assert isinstance(emb, TextEmbedder)
        assert emb.info.dims == DIMS
        out = emb.embed_texts(["abc", "", "a robot arm"])
        assert out.shape == (3, DIMS) and out.dtype == np.float32
        assert not out[1].any()
        np.testing.assert_allclose(np.linalg.norm(out[[0, 2]], axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(out, emb.embed_texts(["abc", "", "a robot arm"]))
        assert emb.embed_texts([]).shape == (0, DIMS)


def test_last_token_pooling_prefix_and_eos(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch)
    with _emb(pooling="last", append_eos=True, query_prefix="q:", document_prefix="d:") as emb:
        emb.embed_texts(["hello"], role="query")
        emb.embed_texts(["hello"], role="document")
    probe, query, doc = rec.token_ids  # the first call is the load-time dims probe
    assert probe[-1] == query[-1] == doc[-1] == 99  # EOS appended
    assert len(query) == len("q:hello") + 1 and query != doc


def test_long_text_is_truncated_to_the_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_mlx(monkeypatch)
    with _emb(max_seq_length=4) as emb:
        emb.embed_texts(["abcdefghij"])
    assert [len(ids) for ids in rec.token_ids] == [4, 4]


def test_text_embedder_roles_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    with _emb() as emb:
        with pytest.raises(TypeError, match="not a single str"):
            emb.embed_texts("hello")  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValueError, match="role"):
            emb.embed_texts(["x"], role="doc")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="pooling"):
        _emb(pooling="max")
    with _emb(dims=DIMS + 1) as emb, pytest.raises(ProviderError, match="dims"):
        emb.embed_texts(["a"])


def test_text_embedder_without_backbone_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)

    def load(path: str) -> tuple[object, FakeTokenizer]:
        return object(), FakeTokenizer(Recorder())

    install_fake_module(monkeypatch, "mlx_lm", load=load)
    with _emb() as emb, pytest.raises(ProviderError, match="hidden-state backbone"):
        emb.embed_texts(["a"])


def test_text_embedder_discovers_dims_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    install_mlx(monkeypatch)
    with _emb(dims=None) as emb:
        assert emb.info.dims == DIMS
