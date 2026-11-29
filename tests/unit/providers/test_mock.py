"""Mock providers: Protocol conformance, determinism, embedding behaviour, factory (P0-06).

White-box tests (P0-27) import the private ``_projection`` cache and seed constants, hence the
file-level ``reportPrivateUsage`` relaxation below.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    ImageTextEmbedder,
    Judge,
    JudgeRequest,
    PhysicsFacts,
    Provider,
    StructuredLLM,
    StructuredOutputError,
    TextEmbedder,
    TSEmbedder,
)
from robosearch.providers.mock import (
    _IMAGE_PROJECTION_SEED,
    _TS_PROJECTION_SEED,
    MockCaptioner,
    MockImageTextEmbedder,
    MockJudge,
    MockStructuredLLM,
    MockTextEmbedder,
    MockTSEmbedder,
    _projection,
    build_mock_provider,
    build_mock_providers,
)
from robosearch.settings import ProviderTaskConfig, Tier, load_providers_config

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
DIMS = 256


def _cos(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)))


def _facts(**kw: object) -> PhysicsFacts:
    base: dict[str, object] = {
        "robot_model": "panda",
        "mjcf_entities": ("red_cube", "table"),
        "event_sequence_tokens": "CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP",
        "peak_contact_force_n": 12.5,
        "task_success": False,
    }
    base.update(kw)
    return PhysicsFacts.model_validate(base)


def _frame(value: int, h: int = 16, w: int = 24) -> NDArray[np.uint8]:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _request(language: str = "en") -> CaptionRequest:
    return CaptionRequest(
        frames=(_frame(10), _frame(200)),
        timestamps_sec=(0.0, 1.0),
        facts=_facts(),
        language=language,
    )


# ----------------------------------------------------------------------------- conformance
def test_protocol_conformance() -> None:
    providers: list[Provider] = [
        MockTextEmbedder(DIMS),
        MockImageTextEmbedder(DIMS),
        MockTSEmbedder(DIMS),
        MockCaptioner(),
        MockStructuredLLM(),
        MockJudge(),
    ]
    for p in providers:
        assert isinstance(p, Provider)
        assert p.info.tier is Tier.MOCK
        assert (p.info.provider, p.info.model, p.info.revision) == ("mock", "mock", "mock")
        assert p.info.task is not None
        p.close()
        p.close()  # idempotent
    assert isinstance(providers[0], TextEmbedder)
    assert isinstance(providers[1], ImageTextEmbedder)
    assert isinstance(providers[2], TSEmbedder)
    assert isinstance(providers[3], Captioner)
    assert isinstance(providers[4], StructuredLLM)
    assert isinstance(providers[5], Judge)


def test_info_dims_and_context_manager() -> None:
    with MockTextEmbedder(DIMS) as emb:
        assert emb.info.dims == DIMS
        assert emb.info.task == "text_embed"
    assert MockImageTextEmbedder(64).info.dims == 64
    assert MockTSEmbedder(32).info.dims == 32
    assert MockCaptioner().info.dims is None
    assert MockJudge().info.task == "judge"
    with pytest.raises(ValueError, match="dims"):
        MockTextEmbedder(0)


# ----------------------------------------------------------------------------- text embedder
def test_text_embedder_shape_dtype_norm() -> None:
    emb = MockTextEmbedder(DIMS)
    out = emb.embed_texts(["pick up the red cube", "slip on the table", "grasp"])
    assert out.shape == (3, DIMS)
    assert out.dtype == np.float32
    assert out.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert emb.embed_texts([]).shape == (0, DIMS)


def test_text_embedder_deterministic_and_role_ignored() -> None:
    emb = MockTextEmbedder(DIMS)
    a = emb.embed_texts(["Pick the cube"], role="query")
    b = emb.embed_texts(["Pick the cube"], role="document")
    c = MockTextEmbedder(DIMS).embed_texts(["pick the CUBE"])
    assert a.tobytes() == b.tobytes() == c.tobytes()


def test_text_embedder_empty_text_is_zero_row_never_nan() -> None:
    out = MockTextEmbedder(DIMS).embed_texts(["", "   \t\n", "...", "real text"])
    assert np.isfinite(out).all()
    assert not out[:3].any()
    assert np.linalg.norm(out[3]) == pytest.approx(1.0, abs=1e-6)


def test_text_embedder_rejects_bare_string() -> None:
    with pytest.raises(TypeError):
        MockTextEmbedder(DIMS).embed_texts("abc")


def test_text_embedder_lexical_overlap_beats_disjoint() -> None:
    emb = MockTextEmbedder(1024)
    q, near, far = emb.embed_texts(
        ["robot grasp red cube", "the robot will grasp a blue cube", "arm drops heavy sphere"]
    )
    assert _cos(q, near) > 0.2
    assert _cos(q, near) > _cos(q, far) + 0.1
    assert _cos(q, q) == pytest.approx(1.0, abs=1e-6)


def test_text_embedder_japanese_bigram_signal() -> None:
    emb = MockTextEmbedder(1024)
    q, near, far = emb.embed_texts(
        ["把持に失敗した", "ロボットが把持に失敗して落下", "力覚スパイクの直後に滑る"]
    )
    assert _cos(q, near) > 0.2
    assert _cos(q, near) > _cos(q, far) + 0.1
    # Japanese has no spaces: without bigrams q and near would share no token at all.
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)


def test_text_embedder_thread_safety() -> None:
    emb = MockTextEmbedder(DIMS)
    texts = [f"episode {i} grasp cube 把持{i}" for i in range(20)]
    expected = emb.embed_texts(texts).tobytes()

    def run(_: int) -> bytes:
        return emb.embed_texts(texts).tobytes()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(32)))
    assert all(r == expected for r in results)


_SUBPROCESS_SNIPPET = """
import hashlib, numpy as np
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
t = MockTextEmbedder(128).embed_texts(["pick the red cube", "把持に失敗"])
i = MockImageTextEmbedder(64).embed_images([np.arange(16*24*3, dtype=np.uint8).reshape(16, 24, 3)])
w = np.sin(np.linspace(0, 20, 100, dtype=np.float32))[None, :, None] * np.ones(
    (1, 100, 16), np.float32
)
s = MockTSEmbedder(32).embed_windows(w.astype(np.float32))
print(hashlib.sha256(t.tobytes() + i.tobytes() + s.tobytes()).hexdigest())
"""


def _digest_in_subprocess(hash_seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_SNIPPET],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=ROOT,
        timeout=60,
    )
    return proc.stdout.strip()


def test_determinism_across_processes_with_different_hash_seeds() -> None:
    frame = np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)
    window = np.sin(np.linspace(0, 20, 100, dtype=np.float32))[None, :, None] * np.ones(
        (1, 100, 16), np.float32
    )
    local = hashlib.sha256(
        MockTextEmbedder(128).embed_texts(["pick the red cube", "把持に失敗"]).tobytes()
        + MockImageTextEmbedder(64).embed_images([frame]).tobytes()
        + MockTSEmbedder(32).embed_windows(window.astype(np.float32)).tobytes()
    ).hexdigest()
    assert _digest_in_subprocess("1") == local
    assert _digest_in_subprocess("2") == local


def test_mock_module_import_pulls_no_heavy_libraries() -> None:
    code = (
        "import sys, robosearch.providers.mock\n"
        "bad = [m for m in ('torch', 'transformers', 'mujoco') if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        timeout=60,
    )
    assert proc.stdout.strip() == ""


# ----------------------------------------------------------------------------- image embedder
def test_image_embedder_shape_norm_determinism() -> None:
    emb = MockImageTextEmbedder(DIMS)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8) for _ in range(3)]
    out = emb.embed_images(frames)
    assert out.shape == (3, DIMS) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert out.tobytes() == emb.embed_images(frames).tobytes()
    assert not np.allclose(out[0], out[1])
    assert emb.embed_images([]).shape == (0, DIMS)


def test_image_embedder_tiny_black_and_invalid_frames() -> None:
    emb = MockImageTextEmbedder(DIMS)
    out = emb.embed_images([_frame(0), _frame(128, h=1, w=1), _frame(255, h=2, w=3)])
    assert np.isfinite(out).all()
    assert not out[0].any()  # all-black frame: zero row
    assert np.linalg.norm(out[1]) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="uint8"):
        emb.embed_images([np.zeros((4, 4, 3), dtype=np.float32)])  # pyright: ignore[reportArgumentType]  # deliberately invalid frame
    with pytest.raises(ValueError, match="H, W, 3"):
        emb.embed_images([np.zeros((4, 4), dtype=np.uint8)])  # pyright: ignore[reportArgumentType]  # deliberately invalid frame


def test_image_embedder_texts_match_text_embedder_space() -> None:
    img = MockImageTextEmbedder(DIMS)
    txt = MockTextEmbedder(DIMS)
    a = img.embed_texts(["red cube grasp"], role="query")
    assert a.tobytes() == txt.embed_texts(["red cube grasp"]).tobytes()
    assert a.shape == (1, DIMS)


# ----------------------------------------------------------------------------- ts embedder
def _waveforms(n: int = 2) -> NDArray[np.float32]:
    t = np.linspace(0.0, 2.0, 100, dtype=np.float64)
    rng = np.random.default_rng(3)
    out = np.empty((n, 100, 16), dtype=np.float32)
    for i in range(n):
        freq = 1.0 + 3.0 * i
        phase = rng.uniform(0, 1, size=16)
        out[i] = (np.sin(2 * np.pi * freq * t[:, None] + phase) * (1 + i)).astype(np.float32)
    return out


def test_ts_embedder_basic_and_spec() -> None:
    emb = MockTSEmbedder(DIMS)
    assert (emb.spec.window_len, emb.spec.sample_rate_hz, emb.spec.channels) == (100, 50.0, 16)
    out = emb.embed_windows(_waveforms(4))
    assert out.shape == (4, DIMS) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert emb.embed_windows(np.zeros((0, 100, 16), np.float32)).shape == (0, DIMS)


def test_ts_embedder_smooth_and_discriminative() -> None:
    emb = MockTSEmbedder(DIMS)
    w = _waveforms(3)
    base = emb.embed_windows(w)
    rng = np.random.default_rng(1)
    noisy = emb.embed_windows((w + 1e-3 * rng.standard_normal(w.shape)).astype(np.float32))
    for i in range(3):
        assert _cos(base[i], noisy[i]) > 0.99
    assert _cos(base[0], base[1]) < 0.95
    assert _cos(base[0], base[2]) < 0.95
    assert _cos(base[0], base[1]) < min(_cos(base[0], noisy[0]), _cos(base[1], noisy[1]))


def test_ts_embedder_validation() -> None:
    emb = MockTSEmbedder(DIMS)
    with pytest.raises(ValueError, match="shape"):
        emb.embed_windows(np.zeros((2, 99, 16), np.float32))
    with pytest.raises(ValueError, match="shape"):
        emb.embed_windows(np.zeros((2, 100, 15), np.float32))
    with pytest.raises(ValueError, match="shape"):
        emb.embed_windows(np.zeros((100, 16), np.float32))
    bad = _waveforms(1)
    bad[0, 5, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        emb.embed_windows(bad)
    bad[0, 5, 3] = np.inf
    with pytest.raises(ValueError, match="NaN or inf"):
        emb.embed_windows(bad)


def test_ts_embedder_constant_window_is_zero_row() -> None:
    emb = MockTSEmbedder(DIMS)
    mixed = np.concatenate([np.full((1, 100, 16), 0.3, np.float32), _waveforms(1)])
    out = emb.embed_windows(mixed)
    assert not out[0].any()
    assert np.isfinite(out).all()
    assert np.linalg.norm(out[1]) == pytest.approx(1.0, abs=1e-6)


def test_ts_embedder_custom_spec_and_short_window() -> None:
    emb = MockTSEmbedder(16, window_len=4, sample_rate_hz=10.0, channels=2)
    out = emb.embed_windows(np.arange(16, dtype=np.float32).reshape(2, 4, 2))
    assert out.shape == (2, 16) and np.isfinite(out).all()


# ----------------------------------------------------------------------------- captioner
def test_captioner_en_mentions_facts() -> None:
    res = MockCaptioner().caption(_request("en"), timeout_sec=5.0)
    assert res.language == "en" and res.usage is None
    assert res.model.provider == "mock"
    for needle in ("panda", "red_cube", "table", "12.5", "failed", "force spike z", "2 keyframes"):
        assert needle in res.text
    assert res.text == MockCaptioner().caption(_request("en")).text


def test_captioner_ja_mentions_facts_and_outcome() -> None:
    res = MockCaptioner().caption(_request("ja"))
    assert res.language == "ja"
    for needle in ("panda", "red_cube", "table", "12.5", "失敗", "2枚"):
        assert needle in res.text
    ok = MockCaptioner().caption(
        CaptionRequest(
            frames=(_frame(1),),
            timestamps_sec=(0.0,),
            facts=_facts(task_success=True, mjcf_entities=(), event_sequence_tokens=""),
            language="ja",
        )
    )
    assert "成功" in ok.text and ok.text.strip()


def test_captioner_unsupported_language_raises() -> None:
    with pytest.raises(ValueError, match="'en' and 'ja'"):
        MockCaptioner().caption(_request("fr"))


# ----------------------------------------------------------------------------- structured LLM
class _AllDefaults(BaseModel):
    mode: str = "default"
    k: int = 5


class _Required(BaseModel):
    query: str
    k: int = 3


def test_structured_llm_defaults_without_responder() -> None:
    res = MockStructuredLLM().generate_json(
        "anything", _AllDefaults, max_retries=0, timeout_sec=1.0
    )
    assert res.value == _AllDefaults()
    assert res.usage is None


def test_structured_llm_required_fields_without_responder_raises() -> None:
    with pytest.raises(StructuredOutputError, match="responder") as ei:
        MockStructuredLLM().generate_json("x", _Required)
    assert ei.value.attempts == 1
    assert ei.value.validation_errors


def test_structured_llm_responder_valid_and_invalid() -> None:
    def good(prompt: str, schema: type[BaseModel]) -> BaseModel:
        assert schema is _Required
        return _Required(query=prompt.upper())

    res = MockStructuredLLM(good).generate_json("find cube", _Required)
    assert res.value.query == "FIND CUBE" and res.usage is None

    class Other(BaseModel):
        unrelated: int = 1

    def wrong(prompt: str, schema: type[BaseModel]) -> BaseModel:
        return Other()

    with pytest.raises(StructuredOutputError) as ei:
        MockStructuredLLM(wrong).generate_json("find cube", _Required)
    assert ei.value.attempts == 1 and ei.value.last_raw_output is not None


# ----------------------------------------------------------------------------- judge
def _judge(query: str, caption: str, facts: PhysicsFacts | None = None) -> int:
    return (
        MockJudge().judge(JudgeRequest(query=query, candidate_caption=caption, facts=facts)).grade
    )


def test_judge_range_determinism_and_ordering() -> None:
    caption = "the panda robot grasps the red cube and then slips"
    identical = _judge(caption, caption)
    partial = _judge("panda sphere", caption)
    disjoint = _judge("sphere falls", caption)
    assert identical == 4
    assert disjoint == 0
    assert 0 < partial < 4
    assert identical >= partial >= disjoint
    for q in ("a", "panda", caption, "把持に失敗"):
        verdict = MockJudge().judge(JudgeRequest(query=q, candidate_caption=caption))
        assert 0 <= verdict.grade <= 4
        assert verdict.rationale and verdict.usage is None
        assert verdict == MockJudge().judge(JudgeRequest(query=q, candidate_caption=caption))


def test_judge_uses_facts() -> None:
    facts = _facts()
    without = _judge("panda red_cube table slip", "unrelated words only")
    with_facts = _judge("panda red cube table slip", "unrelated words only", facts)
    assert with_facts > without


# ----------------------------------------------------------------------------- factory
def test_factory_from_shipped_config(tmp_path: Path) -> None:
    """The mock factory serves the shipped config's SHAPE (same tasks and dims, mock tier).

    The shipped file pins local models since Phase 2 (a non-mock row makes the mock factory
    raise), so the rows are rewritten to mock here while keeping every configured ``dims``.
    """
    import json

    import yaml

    shipped = load_providers_config(ROOT / "configs" / "providers.yaml")
    raw = yaml.safe_load((ROOT / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    mocked: dict[str, object] = {}
    for name, row in raw.items():
        entry: dict[str, object] = {"tier": "mock", "provider": "mock"}
        if "dims" in row:
            entry["dims"] = row["dims"]
        mocked[name] = entry
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(mocked), encoding="utf-8")  # JSON is valid YAML
    cfg = load_providers_config(path)
    assert set(cfg.tasks()) == set(shipped.tasks())
    built = build_mock_providers(cfg)
    assert set(built) == set(cfg.tasks())
    assert isinstance(built["text_embed"], TextEmbedder)
    assert isinstance(built["video_embed"], ImageTextEmbedder)
    assert isinstance(built["ts_embed"], TSEmbedder)
    assert isinstance(built["captioner"], Captioner)
    assert isinstance(built["router_llm"], StructuredLLM)
    assert isinstance(built["judge"], Judge)
    for name, provider in built.items():
        assert provider.info.task == name
        assert provider.info.dims == cfg.get(name).dims
        assert (provider.info.provider, provider.info.model, provider.info.revision) == (
            cfg.get(name).manifest_identity()
        )


def test_factory_router_fallback_and_ts_extra() -> None:
    fb = build_mock_provider(
        "router_llm_fallback", ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    )
    assert isinstance(fb, StructuredLLM) and fb.info.task == "router_llm_fallback"
    ts = build_mock_provider(
        "ts_embed",
        ProviderTaskConfig(
            tier=Tier.MOCK, provider="mock", dims=8, extra={"window_len": 20, "channels": 3}
        ),
    )
    assert isinstance(ts, MockTSEmbedder)
    assert (ts.spec.window_len, ts.spec.channels, ts.spec.sample_rate_hz) == (20, 3, 50.0)


def test_factory_rejects_non_mock_tier_and_bad_task() -> None:
    local = ProviderTaskConfig(
        tier=Tier.LOCAL, provider="hf_local", model="m", revision="abcdef1", dims=8
    )
    with pytest.raises(ValueError, match="tier 'mock'"):
        build_mock_provider("text_embed", local)
    mock_cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8)
    with pytest.raises(ValueError, match="unknown provider task"):
        build_mock_provider("nope", mock_cfg)
    with pytest.raises(ValueError, match="requires dims"):
        build_mock_provider("text_embed", ProviderTaskConfig(tier=Tier.MOCK, provider="mock"))


# ------------------------------------------------------------------- P0-27 hardening (MK10-MK29)
def _embedder_factories() -> list[Callable[[int], object]]:
    return [
        lambda d: MockTextEmbedder(d),
        lambda d: MockImageTextEmbedder(d),
        lambda d: MockTSEmbedder(d),
    ]


@pytest.mark.parametrize("make", _embedder_factories())
@pytest.mark.parametrize("dims", [0, -1, -256])
def test_embedders_reject_dims_below_one(make: Callable[[int], object], dims: int) -> None:
    with pytest.raises(ValueError, match=r"dims must be a positive integer \(>= 1\)"):
        make(dims)


@pytest.mark.parametrize("make", _embedder_factories())
def test_embedders_accept_dims_one(make: Callable[[int], object]) -> None:
    make(1)


def test_embedder_rejects_bool_and_non_int_dims() -> None:
    with pytest.raises(TypeError, match="dims must be an int"):
        MockTextEmbedder(True)
    with pytest.raises(TypeError, match="dims must be an int"):
        MockTextEmbedder(2.5)  # pyright: ignore[reportArgumentType]  # deliberately invalid


def test_factory_rejects_zero_dims_from_config() -> None:
    cfg = ProviderTaskConfig.model_construct(tier=Tier.MOCK, provider="mock", dims=0, extra={})
    with pytest.raises(ValueError, match="dims must be a positive integer"):
        build_mock_provider("text_embed", cfg)


def test_projection_cache_returns_read_only_shared_matrix() -> None:
    first = _projection(_IMAGE_PROJECTION_SEED, 6, 5)
    again = _projection(_IMAGE_PROJECTION_SEED, 6, 5)
    assert first is again  # served from the LRU cache, not rebuilt
    assert first.flags.writeable is False
    assert first.shape == (6, 5)
    with pytest.raises(ValueError, match="read-only"):
        first[0, 0] = 1.0
    cold = _projection(_TS_PROJECTION_SEED, 7, 3)
    assert cold.flags.writeable is False


def test_image_and_ts_projection_seeds_are_independent() -> None:
    """Same bytes in (same shape), different seeds -> different, uncorrelated projections."""
    img = _projection(_IMAGE_PROJECTION_SEED, 48, 16)
    ts = _projection(_TS_PROJECTION_SEED, 48, 16)
    assert _IMAGE_PROJECTION_SEED != _TS_PROJECTION_SEED
    assert img is not ts
    assert not np.allclose(img, ts)
    corr = float(np.corrcoef(img.ravel(), ts.ravel())[0, 1])
    assert abs(corr) < 0.15
    features = np.random.default_rng(0).standard_normal((1, 48))
    a: NDArray[np.float64] = (features @ img)[0]
    b: NDArray[np.float64] = (features @ ts)[0]
    cosine = float(a @ b) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
    assert abs(cosine) < 0.9


@pytest.mark.parametrize("key", ["window_len", "channels"])
@pytest.mark.parametrize("value", [True, False, 20.5, 0.5, float("nan"), float("inf"), "20", None])
def test_factory_rejects_non_integer_ts_extra(key: str, value: object) -> None:
    cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8, extra={key: value})
    with pytest.raises(ValueError, match=rf"extra\.{key} must be"):
        build_mock_provider("ts_embed", cfg)


@pytest.mark.parametrize("key", ["window_len", "channels"])
def test_factory_ts_extra_accepts_integral_values(key: str) -> None:
    for value in (20, 20.0):
        cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8, extra={key: value})
        ts = build_mock_provider("ts_embed", cfg)
        assert isinstance(ts, MockTSEmbedder)
        got = ts.spec.window_len if key == "window_len" else ts.spec.channels
        assert got == 20
        assert isinstance(got, int)


def test_factory_ts_extra_rejects_non_positive_sizes() -> None:
    for key in ("window_len", "channels"):
        cfg = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8, extra={key: 0})
        with pytest.raises(ValueError, match=key):
            build_mock_provider("ts_embed", cfg)


# -- judge buckets: (shared tokens k, union size u, expected grade); jaccard = k / u exactly
_JUDGE_TABLE = [
    (0, 4, 0),
    (1, 100, 1),  # 0.010
    (1, 21, 1),  # 0.0476: just below 0.05
    (1, 20, 2),  # 0.05 exactly -> bucket 2 (>=)
    (1, 10, 2),  # 0.10
    (5, 34, 2),  # 0.1471: just below 0.15
    (3, 20, 3),  # 0.15 exactly -> bucket 3
    (1, 5, 3),  # 0.20
    (7, 24, 3),  # 0.2917: just below 0.30
    (3, 10, 4),  # 0.30 exactly -> bucket 4
    (1, 2, 4),
    (3, 3, 4),  # identical sets
]


def _judge_with_overlap(shared: int, union: int) -> tuple[int, str]:
    only = union - shared
    q_only, c_only = only // 2, only - only // 2
    common = [f"s{i}x" for i in range(shared)]
    query = " ".join(common + [f"q{i}x" for i in range(q_only)]) or "zzqueryonly"
    caption = " ".join(common + [f"c{i}x" for i in range(c_only)]) or "zzcaptiononly"
    verdict = MockJudge().judge(JudgeRequest(query=query, candidate_caption=caption))
    return verdict.grade, verdict.rationale


@pytest.mark.parametrize(("shared", "union", "grade"), _JUDGE_TABLE)
def test_judge_grade_bucket_boundaries(shared: int, union: int, grade: int) -> None:
    got, rationale = _judge_with_overlap(shared, union)
    assert f"{shared} shared of {union}" in rationale  # the construction is what we think it is
    assert got == grade


def test_judge_union_empty_gives_zero_grade_via_punctuation_only() -> None:
    assert _judge("...", "!!!") == 0


# -- text embedder: NFKC, CJK unigram, term frequency
def _fullwidth(text: str) -> str:
    """ASCII -> fullwidth forms (U+FF01..U+FF5E, space -> U+3000); NFKC maps them back."""
    return "".join("\u3000" if c == " " else chr(ord(c) + 0xFEE0) for c in text)


def test_text_nfkc_fullwidth_equals_ascii() -> None:
    emb = MockTextEmbedder(DIMS)
    wide_text = _fullwidth("ROBOT grasp")
    assert wide_text != "ROBOT grasp" and wide_text.isascii() is False
    wide = emb.embed_texts([wide_text])
    ascii_ = emb.embed_texts(["ROBOT grasp"])
    assert wide.tobytes() == ascii_.tobytes()
    assert np.linalg.norm(wide[0]) == pytest.approx(1.0, abs=1e-6)
    half_kana = emb.embed_texts(["\uff76\uff85"])  # half-width katakana normalises to full-width
    assert half_kana.tobytes() == emb.embed_texts(["\u30ab\u30ca"]).tobytes()


def test_text_cjk_single_character_run_yields_unigram() -> None:
    emb = MockTextEmbedder(4096)
    one, one_plus = emb.embed_texts(["把", "把 a"])
    # features: {w:把, u:把} vs {w:把, u:把, w:a}  ->  cos = 2 / sqrt(2*3) ~ 0.8165
    # (without the unigram it would be 1 / sqrt(2) ~ 0.7071)
    assert _cos(one, one_plus) == pytest.approx(2 / np.sqrt(6), abs=0.01)


def test_text_cjk_run_feature_counts() -> None:
    emb = MockTextEmbedder(4096)
    two, two_plus = emb.embed_texts(["把握", "把握 a"])  # {w, b} vs {w, b, w:a}
    assert _cos(two, two_plus) == pytest.approx(2 / np.sqrt(6), abs=0.01)
    three, three_plus = emb.embed_texts(["把握力", "把握力 a"])
    assert _cos(three, three_plus) == pytest.approx(3 / np.sqrt(12), abs=0.01)  # {w, b, b} + w:a


def test_text_term_frequency_changes_vector() -> None:
    emb = MockTextEmbedder(4096)
    once, repeated, cube, grasp = emb.embed_texts(
        ["cube grasp", "cube cube cube grasp", "cube", "grasp"]
    )
    assert once.tobytes() != repeated.tobytes()
    assert _cos(repeated, cube) == pytest.approx(3 / np.sqrt(10), abs=0.01)
    assert _cos(repeated, grasp) == pytest.approx(1 / np.sqrt(10), abs=0.01)
    assert _cos(once, cube) == pytest.approx(1 / np.sqrt(2), abs=0.01)


# -- TS embedder: centring and short windows
def _tone_windows() -> NDArray[np.float32]:
    t = np.linspace(0.0, 2.0, 100)
    phase = np.random.default_rng(3).uniform(0, 1, 16)
    return np.stack([np.sin(2 * np.pi * f * t[:, None] + phase) for f in (1, 4, 9)]).astype(
        np.float32
    )


def test_ts_constant_offset_changes_embedding_monotonically() -> None:
    emb = MockTSEmbedder(DIMS)
    w = _tone_windows()
    base = emb.embed_windows(w)
    cosines = [
        [_cos(base[i], emb.embed_windows(w + np.float32(off))[i]) for i in range(3)]
        for off in (0.0, 0.25, 1.0, 3.0)
    ]
    assert all(c == pytest.approx(1.0, abs=1e-5) for c in cosines[0])
    for i in range(3):
        series = [row[i] for row in cosines]
        assert series == sorted(series, reverse=True)  # larger offset -> further away
        assert series[1] > 0.95  # a tiny offset barely moves it (std/spectrum unchanged)
        assert series[3] < 0.5


def test_ts_feature_centring_decorrelates_large_offsets() -> None:
    """Centring removes the common positive component: a huge DC offset ends up unrelated to
    the original instead of staying parallel (without centring cos stays >= ~0.19)."""
    emb = MockTSEmbedder(DIMS)
    w = _tone_windows()
    base = emb.embed_windows(w)
    shifted = emb.embed_windows(w + np.float32(10.0))
    for i in range(3):
        assert _cos(base[i], shifted[i]) < 0.1


@pytest.mark.parametrize("window_len", [1, 2, 3, 4, 7, 8, 9])
def test_ts_short_windows_are_handled_without_nan(window_len: int) -> None:
    """Windows shorter than the 8-band spectrum have fewer FFT bins than bands: still finite."""
    emb = MockTSEmbedder(16, window_len=window_len, sample_rate_hz=10.0, channels=2)
    rng = np.random.default_rng(window_len)
    out = emb.embed_windows(rng.standard_normal((3, window_len, 2)).astype(np.float32))
    assert out.shape == (3, 16) and np.isfinite(out).all()
    norms = np.linalg.norm(out, axis=1)
    if window_len == 1:  # a single sample is constant by definition -> degenerate zero rows
        assert not out.any()
    else:
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_ts_zero_window_len_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="window_len"):
        MockTSEmbedder(8, window_len=0)
    with pytest.raises(ValueError, match="channels"):
        MockTSEmbedder(8, channels=0)
