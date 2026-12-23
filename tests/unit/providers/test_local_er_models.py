"""``LocalEmbodiedReasoner`` against the REAL pinned Qwen2-VL-2B (``@pytest.mark.models``; darwin).

Heavy: run under ``uv run python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync
pytest -m models tests/unit/providers/test_local_er_models.py``. Skips when the weights are not in
the local Hugging Face cache; never downloads.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from robosearch.providers.base import ERFrame, ERRequest
from robosearch.providers.local_er import LocalEmbodiedReasoner
from robosearch.schemas.er import ERProgressAnswer
from robosearch.schemas.errors import StructuredOutputError
from tests.unit.providers.local_support import local_cfg, require_cached

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
]

QWEN_VL = ("mlx-community/Qwen2-VL-2B-Instruct-4bit", "01af461cdb9574acc09084a0ef94e216e142b085")


@require_cached(*QWEN_VL)
def test_real_baseline_answers_or_is_rejected_never_prose() -> None:
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    image[80:140, 90:150] = (200, 40, 40)  # a red square on black
    request = ERRequest(
        prompt="The task is to lift the red square. How far is the task progressed?",
        max_output_tokens=64,
        frames=(ERFrame(image=image, t_sec=0.0, camera="third", label="F00"),),
    )
    cfg = local_cfg("mlx_local", QWEN_VL[0], revision=QWEN_VL[1], extra={"max_new_tokens": 64})
    with LocalEmbodiedReasoner(cfg, task="er_baseline") as reasoner:
        try:
            first = reasoner.reason_json(request, ERProgressAnswer, max_retries=1, timeout_sec=120)
        except StructuredOutputError as exc:
            # a 2B model may fail the format: the contract is a typed rejection, not prose
            assert exc.attempts == 2 and exc.last_raw_output is not None
            return
        second = reasoner.reason_json(request, ERProgressAnswer, max_retries=1, timeout_sec=120)
    assert first.value == second.value  # greedy decoding is repeatable
    assert first.usage is not None and first.usage.cost_usd == 0.0
