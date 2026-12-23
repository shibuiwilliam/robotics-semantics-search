"""``MlxPolicyGenerator`` (task ``casp_gen``) against fake ``mlx_lm`` modules (hermetic)."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from robosearch.providers import mlx_local
from robosearch.providers.base import PolicyGenerator, PolicyMessage, PolicyRequest
from robosearch.providers.factory import build_provider
from robosearch.providers.mlx_local import MlxGenerator, MlxPolicyGenerator
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import ProviderTaskConfig, Tier
from tests.unit.providers.local_support import SHA, install_fake_module, local_cfg, patch_resolver

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
]

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
PIN = "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"


class Rec:
    def __init__(self) -> None:
        self.threads: dict[str, int] = {}
        self.chats: list[Any] = []
        self.prompts: list[str] = []
        self.kwargs: list[dict[str, Any]] = []
        self.loaded: list[str] = []
        self.cleared = 0


class Tok:
    def __init__(self, rec: Rec) -> None:
        self.rec = rec

    def apply_chat_template(self, messages: Any, **kw: Any) -> str:
        assert kw == {"add_generation_prompt": True, "tokenize": False}
        self.rec.chats.append(messages)
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def encode(self, text: str) -> list[int]:
        return [0] * ((len(text) + 3) // 4)


def _resp(text: str, **fields: Any) -> Any:
    return type("R", (), {"text": text, **fields})()


def install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pieces: tuple[str, ...] = ("```python\n", "def policy(ctx, objective):\n    pass\n", "```"),
    final: dict[str, Any] | None = None,
) -> Rec:
    """Fake ``mlx_lm``; ``final`` are the attributes of the LAST response (the real library puts
    token counts and ``finish_reason`` there), ``None`` gives bare ``.text`` responses."""
    rec = Rec()

    def clear_cache() -> None:
        rec.cleared += 1

    install_fake_module(monkeypatch, "mlx", __path__=[])
    install_fake_module(monkeypatch, "mlx.core", clear_cache=clear_cache)

    def lm_load(path: str) -> tuple[object, Tok]:
        rec.threads["load"] = threading.get_ident()
        rec.loaded.append(path)
        return object(), Tok(rec)

    def lm_stream(model: Any, tokenizer: Any, prompt: str, **kw: Any) -> Iterator[Any]:
        rec.threads["generate"] = threading.get_ident()
        rec.prompts.append(prompt)
        rec.kwargs.append(kw)
        for i, piece in enumerate(pieces):
            last = i == len(pieces) - 1
            yield _resp(piece, **((final or {}) if last else {}))

    install_fake_module(monkeypatch, "mlx_lm", load=lm_load, stream_generate=lm_stream)
    patch_resolver(monkeypatch, mlx_local)
    return rec


def _cfg(**extra: Any) -> ProviderTaskConfig:
    return local_cfg("mlx_local", MODEL, revision=PIN, extra={"max_new_tokens": 1024, **extra})


def _request(max_new_tokens: int = 256, *, repair: bool = False) -> PolicyRequest:
    messages = [PolicyMessage("user", "TASK_ID: casp-dev-03\nWhich shape fails most?")]
    if repair:
        messages += [PolicyMessage("assistant", "def policy(): ..."), PolicyMessage("user", "{}")]
    return PolicyRequest(
        system="You write PolicyPy.",
        messages=tuple(messages),
        prompt_version="casp-gen-v1",
        max_new_tokens=max_new_tokens,
    )


def test_builds_lazily_reports_the_pin_and_is_a_policy_generator_only() -> None:
    gen = build_provider("casp_gen", _cfg())
    try:
        assert type(gen) is MlxPolicyGenerator and isinstance(gen, PolicyGenerator)
        assert not isinstance(gen, MlxGenerator)  # no caption/judge surface
        info = gen.info
        assert (info.provider, info.model, info.revision) == ("mlx_local", MODEL, PIN)
        assert info.tier is Tier.LOCAL and info.task == "casp_gen" and info.dims is None
    finally:
        gen.close()


def test_construction_imports_no_mlx_and_loads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [m for m in sys.modules if m == "mlx" or m.startswith(("mlx.", "mlx_lm"))]:
        monkeypatch.delitem(sys.modules, name)
    gen = MlxPolicyGenerator(_cfg())
    assert gen.info.model == MODEL and gen.last_stats is None and gen.last_finish_reason is None
    assert not any(m == "mlx" or m.startswith(("mlx.", "mlx_lm")) for m in sys.modules)
    gen.close()


def test_returns_the_raw_text_and_the_reported_token_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install(
        monkeypatch,
        final={
            "prompt_tokens": 123,
            "generation_tokens": 17,
            "finish_reason": "stop",
            "prompt_tps": 400.0,
            "generation_tps": 25.5,
            "peak_memory": 5.1,
        },
    )
    request = _request()
    with MlxPolicyGenerator(_cfg()) as gen:
        result = gen.generate(request)
        assert result.text == "```python\ndef policy(ctx, objective):\n    pass\n```"  # raw
        assert result.request_sha256 == request.content_sha256
        usage = result.usage
        assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 123, 17)
        assert usage.cost_usd == 0.0 and usage.cached is False
        stats = gen.last_stats
        assert stats is not None and gen.last_finish_reason == "stop"
        assert (stats.prompt_tps, stats.generation_tps, stats.peak_memory_gb) == (400.0, 25.5, 5.1)
    assert rec.loaded == [f"/snap/{MODEL}"]
    assert rec.cleared == 1


def test_chat_template_gets_system_then_alternating_messages_greedy_and_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install(monkeypatch)
    with MlxPolicyGenerator(_cfg()) as gen:
        gen.generate(_request(512, repair=True))
    assert [m["role"] for m in rec.chats[0]] == ["system", "user", "assistant", "user"]
    assert rec.chats[0][0]["content"] == "You write PolicyPy."
    assert rec.prompts[0].startswith("<system>You write PolicyPy.<user>TASK_ID: casp-dev-03")
    assert rec.prompts[0].endswith("<assistant>")
    assert rec.kwargs == [{"max_tokens": 512}]  # no sampler: the mlx_lm default is argmax


def test_all_mlx_work_runs_on_one_worker_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install(monkeypatch)
    with MlxPolicyGenerator(_cfg()) as gen:
        gen.generate(_request())
        gen.generate(_request())
    assert rec.threads["load"] == rec.threads["generate"] != threading.get_ident()
    assert len(rec.loaded) == 1  # loaded once


@pytest.mark.parametrize(
    ("final", "expected"),
    [
        ({"finish_reason": "length", "generation_tokens": 256}, "length"),
        ({"finish_reason": "stop", "generation_tokens": 40}, "stop"),
        ({"generation_tokens": 256}, "length"),  # not reported: the cap was reached
        ({"generation_tokens": 40}, "stop"),
    ],
)
def test_finish_reason_is_reported_or_inferred(
    monkeypatch: pytest.MonkeyPatch, final: dict[str, Any], expected: str
) -> None:
    install(monkeypatch, final=final)
    with MlxPolicyGenerator(_cfg()) as gen:
        gen.generate(_request(256))
        assert gen.last_finish_reason == expected


def test_token_counts_fall_back_to_the_tokenizer_when_not_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, pieces=("abcdefgh",))
    with MlxPolicyGenerator(_cfg()) as gen:
        result = gen.generate(_request())
        assert result.usage.output_tokens == 2
        assert result.usage.input_tokens > 0
        assert gen.last_finish_reason == "stop"


def test_timeout_is_honoured_between_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
    with (
        MlxPolicyGenerator(_cfg()) as gen,
        pytest.raises(ProviderUnavailableError, match="timeout"),
    ):
        gen.generate(_request(), timeout_sec=1e-9)
    with MlxPolicyGenerator(_cfg()) as gen, pytest.raises(ValueError, match="timeout_sec"):
        gen.generate(_request(), timeout_sec=-1.0)


def test_request_above_the_configured_cap_is_refused_below_is_honoured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install(monkeypatch)
    with MlxPolicyGenerator(_cfg(max_new_tokens=300)) as gen:
        with pytest.raises(ValueError, match="cap"):
            gen.generate(_request(301))
        gen.generate(_request(300))
        gen.generate(_request(10))
    assert [k["max_tokens"] for k in rec.kwargs] == [300, 10]
    default_cap = local_cfg("mlx_local", MODEL, revision=PIN)
    with MlxPolicyGenerator(default_cap) as default, pytest.raises(ValueError, match="cap"):
        default.generate(_request(2000))  # default cap 1024


def test_wrong_inputs_and_config() -> None:
    with MlxPolicyGenerator(_cfg()) as gen, pytest.raises(TypeError, match="PolicyRequest"):
        gen.generate("prompt")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="model_class"):
        MlxPolicyGenerator(_cfg(model_class="vlm"))
    with pytest.raises(ValueError, match="max_new_tokens"):
        MlxPolicyGenerator(_cfg(max_new_tokens=0))
    mock_row = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    with pytest.raises(ValueError, match="mlx_local requires"):
        MlxPolicyGenerator(mock_row)


def test_missing_weights_raise_unavailable_naming_the_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)

    def missing(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        del allow_download
        raise ProviderUnavailableError(f"{model}@{revision} is not in the local cache")

    monkeypatch.setattr(mlx_local, "resolve_local_snapshot", missing)
    with MlxPolicyGenerator(_cfg()) as gen, pytest.raises(ProviderUnavailableError, match=PIN):
        gen.generate(_request())


def test_other_mlx_tasks_still_build_the_generic_generator() -> None:
    built = build_provider("judge", local_cfg("mlx_local", "org/m", revision=SHA))
    try:
        assert type(built) is MlxGenerator
    finally:
        built.close()
