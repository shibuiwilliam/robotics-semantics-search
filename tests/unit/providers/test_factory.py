"""Provider factory: every locally permitted (provider, task) pair builds; api tier is refused."""

from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers import factory
from robosearch.providers.base import (
    Captioner,
    EmbodiedReasoner,
    ERFrame,
    ERRequest,
    ImageTextEmbedder,
    Judge,
    Provider,
    ProviderInfo,
    StructuredLLM,
    StructuredResult,
    TextEmbedder,
)
from robosearch.providers.factory import build_provider, build_providers
from robosearch.providers.hf_local import HfGenerator, HfImageTextEmbedder, HfTextEmbedder
from robosearch.providers.mlx_local import MlxGenerator, MlxTextEmbedder
from robosearch.providers.mock import MockTextEmbedder
from robosearch.providers.ollama import OllamaGenerator
from robosearch.schemas.er import ERMoment
from robosearch.schemas.errors import ApiNotAllowedError, ProviderUnavailableError
from robosearch.settings import (
    ER_API_TASKS,
    PROVIDER_TASKS,
    DeviceChoice,
    ProviderTaskConfig,
    Tier,
    load_providers_config,
)
from tests.unit.providers.local_support import SHA, local_cfg

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
LLM_TASKS = ("captioner", "router_llm", "router_llm_fallback", "judge")
ER_TASKS = (*ER_API_TASKS, "er_baseline")

needs_darwin = pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only")


def _cfg(provider: str, task: str) -> ProviderTaskConfig:
    pin = SHA if provider in ("hf_local", "mlx_local") else None
    dims = 16 if task in ("text_embed", "video_embed", "ts_embed") else None
    return local_cfg(provider, "org/model", revision=pin, dims=dims)


@pytest.mark.parametrize("task", ["text_embed", "video_embed", "ts_embed", *LLM_TASKS])
@pytest.mark.parametrize("provider", ["hf_local", "mlx_local", "ollama"])
def test_every_permitted_local_pair_builds_or_is_explicitly_unimplemented(
    provider: str, task: str
) -> None:
    cfg = _cfg(provider, task)
    if task not in PROVIDER_TASKS[provider]:
        with pytest.raises(ValueError, match="cannot serve"):
            build_provider(task, cfg)
        return
    if provider == "mlx_local" and sys.platform != "darwin":
        pytest.skip("mlx_local is darwin only")
    if (provider, task) == ("hf_local", "ts_embed"):
        with pytest.raises(ProviderUnavailableError, match="robosearch-ts-summary"):
            build_provider(task, cfg)
        return
    built = build_provider(task, cfg)
    try:
        assert isinstance(built, Provider)
        assert built.info.provider == provider and built.info.task == task
        assert built.info.tier is Tier.LOCAL and built.info.model == "org/model"
        expected: dict[tuple[str, str], type] = {
            ("hf_local", "text_embed"): HfTextEmbedder,
            ("hf_local", "video_embed"): HfImageTextEmbedder,
            ("mlx_local", "text_embed"): MlxTextEmbedder,
        }
        default = {"hf_local": HfGenerator, "mlx_local": MlxGenerator, "ollama": OllamaGenerator}
        assert type(built) is expected.get((provider, task), default[provider])
        if task in LLM_TASKS:
            assert isinstance(built, Captioner | StructuredLLM | Judge)
        if task == "text_embed":
            assert isinstance(built, TextEmbedder)
        if task == "video_embed":
            assert isinstance(built, ImageTextEmbedder)
    finally:
        built.close()


def test_hf_local_ts_embed_builds_the_summary_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.providers import ts_summary
    from tests.unit.providers.test_ts_summary import synthetic_artifact

    art = synthetic_artifact()
    art.write(tmp_path / "ts.json")
    monkeypatch.setattr(ts_summary, "default_artifact_roots", lambda: (tmp_path,))
    cfg = local_cfg(
        "hf_local",
        "robosearch-ts-summary",
        revision=art.revision,
        dims=80,
        extra={"artifact": "ts.json"},
    )
    built = build_provider("ts_embed", cfg)
    try:
        assert type(built) is ts_summary.SummaryTSEmbedder
        assert built.info.model == "robosearch-ts-summary" and built.info.task == "ts_embed"
        assert built.info.revision == art.revision and built.info.dims == 80
    finally:
        built.close()


def test_building_does_not_load_a_model() -> None:
    built = build_provider("text_embed", _cfg("hf_local", "text_embed"))
    assert isinstance(built, HfTextEmbedder) and built.device is None
    built.close()


def test_mock_tier_is_built_by_the_mock_factory() -> None:
    cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=12)
    built = build_provider("text_embed", cfg)
    assert isinstance(built, MockTextEmbedder) and built.info.dims == 12


@pytest.mark.parametrize("provider", ["openai_api", "gemini_api"])
def test_api_tier_is_refused_with_a_clear_error(provider: str) -> None:
    cfg = ProviderTaskConfig(tier=Tier.API, provider=provider, model="m", budget_usd=1.0)
    with pytest.raises(ProviderUnavailableError, match="API guard") as err:
        build_provider("judge", cfg)
    assert not isinstance(err.value, ApiNotAllowedError)


def test_usage_sink_is_accepted_and_unused_for_local_providers() -> None:
    class Sink:
        def check(self, task: str, estimated_cost_usd: float) -> None:
            raise AssertionError("local providers never call the sink")

        def record(self, usage: object, *, task: str) -> None:
            raise AssertionError("local providers never call the sink")

    built = build_provider("router_llm", _cfg("ollama", "router_llm"), usage_sink=Sink())  # type: ignore[arg-type]
    assert isinstance(built, OllamaGenerator)
    built.close()


def test_device_defaults_to_settings_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[DeviceChoice] = []

    class Spy(HfTextEmbedder):
        def __init__(self, cfg: ProviderTaskConfig, *, task: str, device: DeviceChoice) -> None:
            captured.append(device)
            super().__init__(cfg, task=task, device=device)

    monkeypatch.setattr(factory, "HfTextEmbedder", Spy)
    monkeypatch.setenv("ROBOSEARCH_DEVICE", "cpu")
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    cfg = _cfg("hf_local", "text_embed")
    build_provider("text_embed", cfg).close()
    build_provider("text_embed", cfg, device=DeviceChoice.MPS).close()
    assert captured == [DeviceChoice.CPU, DeviceChoice.MPS]


@needs_darwin
def test_build_providers_from_the_committed_config_is_lazy_and_pinned() -> None:
    """Pins: local models (built lazily); mock router; local 7B judge (Phase 3, Q-6); the local
    ER baseline (Phase 7). The four committed ER api rows are skipped, not built (P7-F5)."""
    from robosearch.providers.local_er import LocalEmbodiedReasoner

    heavy = ("mlx", "mlx_lm", "mlx_vlm", "torch", "transformers")

    def heavy_loaded() -> set[str]:
        return {m for m in heavy if m in sys.modules}

    config = load_providers_config(ROOT / "configs" / "providers.yaml")
    assert config.router_llm_fallback is None
    before = heavy_loaded()
    built = build_providers(config)
    assert heavy_loaded() == before  # building is lazy: no weights, nothing heavy imported
    try:
        required = {"text_embed", "video_embed", "ts_embed", "captioner", "router_llm", "judge"}
        optional_casp: set[str] = {"casp_gen"} if config.casp_gen is not None else set()
        assert set(built) == required | {"er_baseline"} | optional_casp
        assert set(built) == set(config.tasks()) - {
            "er_bench",
            "er_judge",
            "er_annotate",
            "media_query",
            "er_agent",  # the row exists from P7-E5a (D-081 ceiling 30); api rows are skipped
        }
        assert not set(built) & set(ER_API_TASKS)
        assert "router_llm_fallback" not in built
        for name in ("text_embed", "video_embed", "ts_embed", "captioner", "judge"):
            assert built[name].info.tier is Tier.LOCAL, name
        assert built["router_llm"].info.tier is Tier.MOCK
        assert built["ts_embed"].info.dims == 80  # the weight-free embedder is real, not lazy
        assert built["ts_embed"].info.revision == config.ts_embed.revision
        baseline = built["er_baseline"]
        assert isinstance(baseline, LocalEmbodiedReasoner)
        assert baseline.info.tier is Tier.LOCAL and baseline.info.task == "er_baseline"
        assert baseline.info.model == "mlx-community/Qwen2-VL-2B-Instruct-4bit"
        assert baseline.info.revision == "01af461cdb9574acc09084a0ef94e216e142b085"
    finally:
        for provider in built.values():
            provider.close()


@needs_darwin
def test_build_providers_mixed_local_config_is_lazy(tmp_path: Path) -> None:
    text = """
text_embed: {tier: local, provider: hf_local, model: org/e5, revision: @SHA@, dims: 384}
video_embed: {tier: local, provider: hf_local, model: org/siglip, revision: @SHA@, dims: 768}
ts_embed: {tier: mock, provider: mock, dims: 256}
captioner: {tier: local, provider: mlx_local, model: org/vlm, revision: @SHA@}
router_llm: {tier: local, provider: ollama, model: "qwen2.5:3b"}
judge: {tier: local, provider: hf_local, model: org/judge, revision: @SHA@}
router_llm_fallback: {tier: api, provider: gemini_api, model: m, budget_usd: 1}
""".replace("@SHA@", SHA)
    path = tmp_path / "providers.yaml"
    path.write_text(text)
    config = load_providers_config(path)
    with pytest.raises(ProviderUnavailableError, match="API guard"):
        build_providers(config)
    without_api = config.model_copy(update={"router_llm_fallback": None})
    built = build_providers(without_api)
    try:
        assert {n: type(p).__name__ for n, p in built.items()} == {
            "text_embed": "HfTextEmbedder",
            "video_embed": "HfImageTextEmbedder",
            "ts_embed": "MockTSEmbedder",
            "captioner": "MlxGenerator",
            "router_llm": "OllamaGenerator",
            "judge": "HfGenerator",
        }
        assert built["text_embed"].info.dims == 384  # configured dims: no model load needed
    finally:
        for provider in built.values():
            provider.close()


# ------------------------------------------------------------------ ER tasks (ADR-0023 D-6)
@pytest.mark.parametrize("task", ER_API_TASKS)
def test_er_api_tasks_are_refused_by_the_factory_like_every_api_row(task: str) -> None:
    cfg = ProviderTaskConfig(
        tier=Tier.API, provider="gemini_api", model="gemini-robotics-er-2-preview", budget_usd=1.0
    )
    with pytest.raises(ProviderUnavailableError, match="API guard") as err:
        build_provider(task, cfg)
    assert not isinstance(err.value, ApiNotAllowedError)


def test_er_tasks_do_not_change_what_the_local_factory_serves() -> None:
    for provider in ("hf_local", "ollama"):
        for task in (*ER_API_TASKS, "er_baseline"):
            assert task not in PROVIDER_TASKS[provider]
            with pytest.raises(ValueError, match="cannot serve"):
                build_provider(task, _cfg(provider, task))
    for task in ER_API_TASKS:  # mlx_local serves only the local baseline
        assert task not in PROVIDER_TASKS["mlx_local"]
        with pytest.raises(ValueError, match="cannot serve"):
            build_provider(task, _cfg("mlx_local", task))
    assert "er_baseline" in PROVIDER_TASKS["mlx_local"]
    mock_row = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=4)
    assert isinstance(build_provider("text_embed", mock_row), MockTextEmbedder)


@pytest.mark.parametrize("task", ER_TASKS)
def test_er_mock_tier_builds_through_the_factory_and_never_spends(task: str) -> None:
    from robosearch.providers.mock_er import MockEmbodiedReasoner, MockERCaptioner, MockERJudge

    cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    built = build_provider(task, cfg)
    assert isinstance(built, MockEmbodiedReasoner) and isinstance(built, EmbodiedReasoner)
    assert built.info.task == task and built.info.tier is Tier.MOCK
    assert isinstance(built, MockERJudge) == (task == "er_judge")
    assert isinstance(built, MockERCaptioner) == (task == "er_annotate")
    assert isinstance(built, Judge) == (task == "er_judge")
    assert isinstance(built, Captioner) == (task == "er_annotate")
    assert built.reason_json(_request(), ERMoment).usage is None
    built.close()


@needs_darwin
def test_er_baseline_local_is_not_routed_to_the_generic_mlx_generator() -> None:
    """P7-A7: ``er_baseline`` builds the ER-specific local provider, not the plain generator.

    Before P7-A7 the factory raised ``ProviderUnavailableError("... delivered by P7-A7")`` for this
    task. Now ``(mlx_local, er_baseline)`` builds ``LocalEmbodiedReasoner`` (a ``MlxGenerator``
    subclass, but an ``EmbodiedReasoner`` the generic generator is not) without loading weights, so
    building stays cheap and offline. The other ``mlx_local`` tasks keep their builders, and the
    api tier is still refused for this task (ADR-0023 D-6).
    """
    from robosearch.providers.local_er import LocalEmbodiedReasoner

    cfg = local_cfg("mlx_local", "mlx-community/Qwen2-VL-2B-Instruct-4bit", revision=SHA)
    built = build_provider("er_baseline", cfg)
    try:
        assert isinstance(built, LocalEmbodiedReasoner) and isinstance(built, EmbodiedReasoner)
        plain = build_provider("judge", cfg)
        assert not isinstance(plain, LocalEmbodiedReasoner)
        plain.close()
        assert built.info.task == "er_baseline" and built.info.tier is Tier.LOCAL
        assert built.info.provider == "mlx_local" and built.info.revision == SHA
    finally:
        built.close()
    api_cfg = ProviderTaskConfig(
        tier=Tier.API, provider="gemini_api", model="gemini-x", budget_usd=1.0
    )
    with pytest.raises(ProviderUnavailableError, match="API guard"):
        build_provider("er_baseline", api_cfg)
    # the other mlx_local tasks keep their builders (no behaviour change)
    other = build_provider("text_embed", _cfg("mlx_local", "text_embed"))
    assert isinstance(other, MlxTextEmbedder)
    other.close()


def test_er_tasks_are_unchanged_for_the_existing_mock_tasks() -> None:
    row = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    for task in ("judge", "captioner", "router_llm"):
        assert type(build_provider(task, row)).__name__ in {
            "MockJudge",
            "MockCaptioner",
            "MockStructuredLLM",
        }


# ------------------------------------------------------------------ ER request contract (base.py)
def _rgb(h: int = 4, w: int = 6, fill: int = 7) -> NDArray[np.uint8]:
    return np.full((h, w, 3), fill, dtype=np.uint8)


def _frame(label: str = "F07", t_sec: float = 3.5, **changes: object) -> ERFrame:
    kwargs: dict[str, object] = {
        "image": _rgb(),
        "t_sec": t_sec,
        "camera": "third_person_cam",
        "label": label,
    }
    return ERFrame(**{**kwargs, **changes})  # type: ignore[arg-type]


def test_er_frame_copies_the_image_read_only_and_renders_its_label_text() -> None:
    source = _rgb()
    frame = _frame(image=source)
    source[:] = 200  # a later change of the caller's buffer must not reach the request
    assert int(frame.image.max()) == 7 and not frame.image.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        frame.image[0, 0, 0] = 1
    assert frame.text == "F07 t=3.500s"  # ADR-0023 D-1: the text sent before the image
    assert _frame(label="F00", t_sec=0.034).text == "F00 t=0.034s"
    assert _frame(label="F12T", t_sec=8.434).text == "F12T t=8.434s"
    assert frame != _frame()  # identity comparison (eq=False): numpy arrays are not comparable


def test_er_frame_image_identity_is_the_decoded_pixel_hash() -> None:
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    expected = hashlib.sha256(
        b"RGB" + (4).to_bytes(4, "big") + (6).to_bytes(4, "big") + image.tobytes()
    ).hexdigest()
    assert _frame(image=image).image_sha256 == expected
    transposed = _frame(image=np.ascontiguousarray(image[::-1]))
    assert transposed.image_sha256 != expected
    wide = np.zeros((2, 3, 3), dtype=np.uint8)
    tall = np.zeros((3, 2, 3), dtype=np.uint8)
    assert _frame(image=wide).image_sha256 != _frame(image=tall).image_sha256  # H and W are hashed


@pytest.mark.parametrize(
    "changes",
    [
        {"image": np.zeros((4, 6, 3), dtype=np.float32)},
        {"image": np.zeros((4, 6), dtype=np.uint8)},
        {"image": np.zeros((4, 6, 4), dtype=np.uint8)},
        {"image": np.zeros((0, 6, 3), dtype=np.uint8)},
        {"t_sec": -0.1},
        {"t_sec": float("nan")},
        {"t_sec": float("inf")},
        {"label": ""},
        {"label": "F 07"},
        {"label": "F07\n"},
        {"camera": ""},
    ],
)
def test_er_frame_rejects(changes: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {
        "image": _rgb(),
        "t_sec": 3.5,
        "camera": "third_person_cam",
        "label": "F07",
        **changes,
    }
    with pytest.raises(ValueError):
        ERFrame(**kwargs)


def _request(**changes: object) -> ERRequest:
    kwargs: dict[str, object] = {
        "prompt": "Did the robot finish the task?",
        "frames": (_frame("F00", 0.0), _frame("F01", 0.5)),
        "max_output_tokens": 2048,
    }
    return ERRequest(**{**kwargs, **changes})  # type: ignore[arg-type]


def test_er_request_defaults_and_immutability() -> None:
    req = _request()
    assert req.thinking_level == "low" and req.tools == () and req.video is None
    assert req.system_instruction is None and req.repeat == 1
    assert isinstance(req.frames, tuple) and [f.label for f in req.frames] == ["F00", "F01"]
    with pytest.raises(AttributeError):
        req.prompt = "x"  # type: ignore[misc]
    listed = _request(frames=[_frame("F00", 0.0)])  # any sequence is accepted and frozen
    assert isinstance(listed.frames, tuple)
    with_options = _request(
        system_instruction="Be precise. Reply with ONLY the JSON.",
        thinking_level="high",
        tools=("code_execution",),
        repeat=3,
    )
    assert with_options.thinking_level == "high" and with_options.repeat == 3


def test_er_request_needs_an_explicit_output_cap() -> None:
    with pytest.raises(TypeError):
        ERRequest(prompt="p")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ERRequest("p", 100)  # type: ignore[misc]  # keyword-only: no positional construction


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"system_instruction": " "},
        {"max_output_tokens": 0},
        {"max_output_tokens": -5},
        {"thinking_level": "extreme"},
        {"tools": ("google_search",)},
        {"repeat": 0},
        {"video": b""},
        {"video": b"\x00\x00\x00\x18ftypmp42"},  # frames AND video: ambiguous send order
        {"frames": ("not a frame",)},
    ],
)
def test_er_request_rejects(changes: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        _request(**changes)


def test_er_request_video_only_and_text_only() -> None:
    clip = _request(frames=(), video=b"\x00\x00\x00\x18ftypmp42")
    assert clip.video is not None and clip.frames == ()
    assert _request(frames=()).frames == ()  # a text-only request (no media) is legal


class _FakeReasoner:
    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(provider="mock", model="mock", tier=Tier.MOCK, task="er_bench")

    def close(self) -> None:
        return None

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del request, max_retries, timeout_sec
        return StructuredResult(value=schema.model_validate({"completion_time_seconds": None}))


def test_embodied_reasoner_protocol_is_structural_and_mirrors_structured_llm() -> None:
    reasoner = _FakeReasoner()
    assert isinstance(reasoner, EmbodiedReasoner) and isinstance(reasoner, Provider)
    assert not isinstance(object(), EmbodiedReasoner)
    result = reasoner.reason_json(_request(), ERMoment)
    assert result.value == ERMoment(completion_time_seconds=None) and result.usage is None
    sig = inspect.signature(EmbodiedReasoner.reason_json)
    assert list(sig.parameters) == ["self", "request", "schema", "max_retries", "timeout_sec"]
    assert sig.parameters["max_retries"].default == 2
    assert sig.parameters["timeout_sec"].default is None
    assert sig.parameters["max_retries"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["timeout_sec"].kind is inspect.Parameter.KEYWORD_ONLY


# ------------------------------------------------------------------ casp_gen (ADR-0024 D-6)
CASP_PIN = "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"
_BASE_ROWS = """
text_embed: {tier: mock, provider: mock, dims: 8}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""


def _providers_yaml(tmp_path: Path, casp_row: str | None) -> Path:
    path = tmp_path / "providers.yaml"
    path.write_text(_BASE_ROWS + (f"casp_gen: {casp_row}\n" if casp_row else ""))
    return path


def test_build_providers_builds_casp_gen_only_when_a_row_exists(tmp_path: Path) -> None:
    from robosearch.providers.mock_policy import MockPolicyGenerator

    absent = build_providers(load_providers_config(_providers_yaml(tmp_path, None)))
    assert "casp_gen" not in absent
    present = build_providers(
        load_providers_config(_providers_yaml(tmp_path, "{tier: mock, provider: mock}"))
    )
    assert isinstance(present["casp_gen"], MockPolicyGenerator)
    assert present["casp_gen"].info.task == "casp_gen"


@needs_darwin
def test_local_casp_gen_row_builds_lazily_with_the_pin(tmp_path: Path) -> None:
    from robosearch.providers.mlx_local import MlxPolicyGenerator

    row = (
        "{tier: local, provider: mlx_local, model: mlx-community/Qwen2.5-7B-Instruct-4bit, "
        f"revision: {CASP_PIN}, extra: {{max_new_tokens: 1024}}}}"
    )
    config = load_providers_config(_providers_yaml(tmp_path, row))
    heavy = ("mlx", "mlx_lm", "mlx_vlm", "torch", "transformers")
    before = {m for m in heavy if m in sys.modules}
    built = build_providers(config)
    try:
        gen = built["casp_gen"]
        assert type(gen) is MlxPolicyGenerator
        assert gen.info.tier is Tier.LOCAL and gen.info.revision == CASP_PIN
        assert {m for m in heavy if m in sys.modules} == before  # nothing loaded or imported
    finally:
        for provider in built.values():
            provider.close()


def test_casp_gen_api_tier_is_refused_by_settings_and_by_the_factory(tmp_path: Path) -> None:
    api = "{tier: api, provider: gemini_api, model: gemini-x, budget_usd: 1}"
    with pytest.raises(ValueError, match="casp_gen"):
        load_providers_config(_providers_yaml(tmp_path, api))
    cfg = ProviderTaskConfig(tier=Tier.API, provider="gemini_api", model="gemini-x", budget_usd=1.0)
    with pytest.raises(ProviderUnavailableError, match="API guard"):
        build_provider("casp_gen", cfg)


def test_casp_gen_local_row_needs_a_pin_and_other_local_providers_cannot_serve_it(
    tmp_path: Path,
) -> None:
    unpinned = "{tier: local, provider: mlx_local, model: org/m}"
    with pytest.raises(ValueError, match="pinned revision"):
        load_providers_config(_providers_yaml(tmp_path, unpinned))
    for provider in ("hf_local", "ollama"):
        assert "casp_gen" not in PROVIDER_TASKS[provider]
        with pytest.raises(ValueError, match="cannot serve"):
            build_provider("casp_gen", _cfg(provider, "casp_gen"))
    assert "casp_gen" in PROVIDER_TASKS["mlx_local"] and "casp_gen" in PROVIDER_TASKS["mock"]
