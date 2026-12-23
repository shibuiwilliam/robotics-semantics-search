"""``MlxPolicyGenerator`` against the REAL pinned 7B weights (``@pytest.mark.models``).

Skipped when ``mlx-community/Qwen2.5-7B-Instruct-4bit`` at the pinned revision is not in the local
Hugging Face cache (never downloads). Heavy: run it under ``scripts/heavy_lock.py``, e.g.
``uv run python scripts/heavy_lock.py -- uv run pytest -m models <this file>``.
"""

from __future__ import annotations

import sys

import pytest

from robosearch.providers.base import PolicyMessage, PolicyRequest
from robosearch.providers.mlx_local import MlxPolicyGenerator
from tests.unit.providers.local_support import local_cfg, require_cached

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
]

QWEN_7B = ("mlx-community/Qwen2.5-7B-Instruct-4bit", "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed")


@require_cached(*QWEN_7B)
def test_policy_generation_smoke_on_the_pinned_7b() -> None:
    cfg = local_cfg("mlx_local", QWEN_7B[0], revision=QWEN_7B[1], extra={"max_new_tokens": 1024})
    request = PolicyRequest(
        system="You write short Python functions. Answer with one fenced python block only.",
        messages=(PolicyMessage("user", "Write `def policy(ctx, objective): return 1`."),),
        prompt_version="casp-gen-v1",
        max_new_tokens=32,
    )
    with MlxPolicyGenerator(cfg) as gen:
        first = gen.generate(request, timeout_sec=300)
        assert first.text.strip() and first.usage.calls == 1 and first.usage.cost_usd == 0.0
        assert first.usage.input_tokens > 0 and 0 < first.usage.output_tokens <= 32
        assert gen.last_finish_reason in ("stop", "length")
        again = gen.generate(request, timeout_sec=300)
    assert again.text == first.text  # greedy: expected identical (measured, not promised)
