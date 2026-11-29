"""mlx_local against REAL cached MLX weights (``@pytest.mark.models``; darwin only).

Heavy: run under ``uv run python scripts/heavy_lock.py -- uv run pytest -m models ...``.
One model is in memory at a time (each test closes its provider).
"""

from __future__ import annotations

import gc
import sys
import time
from typing import Any

import numpy as np
import psutil
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers.base import CaptionRequest, JudgeRequest, PhysicsFacts
from robosearch.providers.mlx_local import MlxGenerator, MlxTextEmbedder
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import ProviderTaskConfig
from tests.unit.providers.local_support import local_cfg, require_cached

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
]

QWEN_15B = ("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "8b403126fc14f14cfc99bb4cfa72ecbc129ea677")
QWEN_3B = ("mlx-community/Qwen2.5-3B-Instruct-4bit", "4f83f8f146fdf28b512a06562b671d7af4fab457")
QWEN_VL = ("mlx-community/Qwen2-VL-2B-Instruct-4bit", "01af461cdb9574acc09084a0ef94e216e142b085")
RSS_TOLERANCE_MB = 400  # allocator caches / lazy imports make RSS noisy; a leak is >> this


class Plan(BaseModel):
    lexical_query: str
    max_force_n: float | None = None


def _cfg(spec: tuple[str, str], **extra: Any) -> ProviderTaskConfig:
    return local_cfg("mlx_local", spec[0], revision=spec[1], extra=extra)


PROMPT = (
    "Parse the search query 'force above 40 N while grasping a cylinder'. "
    "lexical_query is the query text; max_force_n is the force bound in newtons."
)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(QWEN_15B, marks=require_cached(*QWEN_15B), id="qwen2.5-1.5b"),
        pytest.param(QWEN_3B, marks=require_cached(*QWEN_3B), id="qwen2.5-3b"),
    ],
)
def test_structured_router_llm_on_real_model(spec: tuple[str, str]) -> None:
    with MlxGenerator(_cfg(spec, max_new_tokens=128), task="router_llm") as gen:
        result = gen.generate_json(PROMPT, Plan, timeout_sec=120)
        assert "cylinder" in result.value.lexical_query and result.value.max_force_n == 40.0
        assert result.usage is None
        first = gen._complete("Say hello.", [], json_schema=None, timeout_sec=120)  # pyright: ignore[reportPrivateUsage]
        again = gen._complete("Say hello.", [], json_schema=None, timeout_sec=120)  # pyright: ignore[reportPrivateUsage]
        assert first == again  # temperature 0 is deterministic
        with pytest.raises(ProviderUnavailableError, match="timeout_sec"):
            gen.generate_json(PROMPT, Plan, timeout_sec=1e-9)


@require_cached(*QWEN_15B)
def test_local_judge_grades_in_range() -> None:
    with MlxGenerator(_cfg(QWEN_15B, max_new_tokens=128), task="judge") as gen:
        verdict = gen.judge(
            JudgeRequest(
                query="gripper slips after force spike",
                candidate_caption="The gripper slips after a force spike.",
            ),
            timeout_sec=120,
        )
    assert 0 <= verdict.grade <= 4 and verdict.usage is None


@require_cached(*QWEN_15B)
def test_text_embedder_mechanics_on_a_decoder_backbone() -> None:
    cfg = local_cfg("mlx_local", QWEN_15B[0], revision=QWEN_15B[1], dims=1536)
    with MlxTextEmbedder(cfg) as emb:
        assert emb.info.dims == 1536
        out = emb.embed_texts(["robot arm", "", "ロボットアーム"])
        assert out.shape == (3, 1536) and out.dtype == np.float32 and np.isfinite(out).all()
        np.testing.assert_allclose(np.linalg.norm(out[[0, 2]], axis=1), 1.0, atol=1e-5)
        assert not out[1].any()
        np.testing.assert_array_equal(emb.embed_texts(["robot arm"]), out[:1])


def _frames() -> list[NDArray[np.uint8]]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(2)]


@require_cached(*QWEN_VL)
def test_vlm_captioner_on_real_model() -> None:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)
    request = CaptionRequest(frames=tuple(_frames()), timestamps_sec=(0.0, 1.0), facts=facts)
    with MlxGenerator(_cfg(QWEN_VL, max_new_tokens=40), task="captioner") as gen:
        first = gen.caption(request, timeout_sec=180)
        assert first.text.strip() and first.model.revision == QWEN_VL[1]
        assert gen.caption(request, timeout_sec=180).text == first.text
        with pytest.raises(ProviderUnavailableError, match="timeout_sec"):
            gen.caption(request, timeout_sec=1e-9)


CUSTOM_CAPTION_PROMPT = (
    "These are keyframes of a robot clip. Write ONE English sentence of at most 25 words "
    "describing the scene colours and shapes. Output only the sentence."
)


@require_cached(*QWEN_VL)
def test_vlm_captioner_honours_a_custom_prompt_on_real_model() -> None:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)
    custom = CaptionRequest(
        frames=tuple(_frames()),
        timestamps_sec=(0.0, 1.0),
        facts=facts,
        prompt=CUSTOM_CAPTION_PROMPT,
    )
    default = CaptionRequest(frames=tuple(_frames()), timestamps_sec=(0.0, 1.0), facts=facts)
    with MlxGenerator(_cfg(QWEN_VL, max_new_tokens=40), task="captioner") as gen:
        start = time.monotonic()
        first = gen.caption(custom, timeout_sec=180)
        elapsed_sec = time.monotonic() - start
        second = gen.caption(custom, timeout_sec=180)
        baseline = gen.caption(default, timeout_sec=180)
    print(f"custom-prompt caption ({elapsed_sec:.2f}s incl. load): {first.text!r}")
    assert first.text.strip() and first.model.revision == QWEN_VL[1]
    assert second.text == first.text  # greedy decoding is deterministic
    assert baseline.text.strip()


@require_cached(*QWEN_15B)
def test_close_releases_memory_across_three_load_cycles() -> None:
    mx: Any = __import__("mlx.core", fromlist=["core"])
    process = psutil.Process()
    rss_mb: list[float] = []
    for _ in range(3):
        gen = MlxGenerator(_cfg(QWEN_15B, max_new_tokens=8), task="router_llm")
        gen._complete("hi", [], json_schema=None, timeout_sec=120)  # pyright: ignore[reportPrivateUsage]
        gen.close()
        del gen
        gc.collect()
        assert mx.get_active_memory() < 100 * 2**20  # weights are freed (documented tolerance)
        rss_mb.append(process.memory_info().rss / 2**20)
    assert rss_mb[2] - rss_mb[0] < RSS_TOLERANCE_MB, rss_mb
