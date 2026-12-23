"""``LocalEmbodiedReasoner`` (task ``er_baseline``) against a fake ``mlx_vlm`` (hermetic)."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from robosearch.providers import mlx_local
from robosearch.providers.base import EmbodiedReasoner, ERFrame, ERRequest, Usage
from robosearch.providers.local_er import LocalEmbodiedReasoner
from robosearch.schemas.er import ERMoment, ERPointList, ERTemporalAnswer
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError, StructuredOutputError
from tests.unit.providers.local_support import SHA, install_fake_module, local_cfg, patch_resolver

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
]

VALID = json.dumps({"completion_frame": "F01", "failure_frame": None, "outcome": "success"})


class Recorder:
    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.calls: list[dict[str, Any]] = []
        self.loaded: list[str] = []


def install_vlm(monkeypatch: pytest.MonkeyPatch, *answers: str) -> Recorder:
    """Fake ``mlx_vlm`` answering the given texts in order (the last one repeats)."""
    rec = Recorder(list(answers))
    install_fake_module(monkeypatch, "mlx", __path__=[])
    install_fake_module(monkeypatch, "mlx.core", clear_cache=lambda: None)

    def load(path: str) -> tuple[object, str]:
        rec.loaded.append(path)
        return type("M", (), {"config": {"fake": True}})(), "processor"

    def template(processor: Any, config: Any, prompt: str, num_images: int) -> str:
        return f"<vlm n={num_images}>{prompt}"

    def stream(
        model: Any, processor: Any, prompt: str, image: list[str] | None, **kw: Any
    ) -> Iterator[Any]:
        index = min(len(rec.calls), len(rec.answers) - 1)
        rec.calls.append({"prompt": prompt, "image": image, **kw})
        text = rec.answers[index]
        mid = len(text) // 2
        for piece in (text[:mid], text[mid:]):
            yield type("R", (), {"text": piece})()

    install_fake_module(
        monkeypatch,
        "mlx_vlm",
        load=load,
        apply_chat_template=template,
        stream_generate=stream,
    )
    patch_resolver(monkeypatch, mlx_local)
    return rec


def _reasoner(**extra: Any) -> LocalEmbodiedReasoner:
    cfg = local_cfg("mlx_local", "mlx/qwen-vl", extra=extra)
    return LocalEmbodiedReasoner(cfg, task="er_baseline")


def _frame(label: str, t_sec: float = 0.0) -> ERFrame:
    return ERFrame(
        image=np.full((6, 8, 3), 5, dtype=np.uint8), t_sec=t_sec, camera="third", label=label
    )


def _request(**changes: Any) -> ERRequest:
    kwargs: dict[str, Any] = {
        "prompt": "Which frame first shows the task completed?",
        "max_output_tokens": 200,
        "frames": (_frame("F00", 0.0), _frame("F01", 0.5)),
    }
    kwargs.update(changes)
    return ERRequest(**kwargs)


def test_protocol_identity_and_lazy_load(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_vlm(monkeypatch, VALID)
    reasoner = _reasoner()
    assert isinstance(reasoner, EmbodiedReasoner)
    info = reasoner.info
    assert (info.provider, info.model, info.revision) == ("mlx_local", "mlx/qwen-vl", SHA)
    assert info.task == "er_baseline" and info.tier.value == "local" and info.dims is None
    assert rec.loaded == []  # nothing loaded until the first call
    reasoner.close()


def test_valid_answer_zero_cost_deterministic_and_prompt_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_vlm(monkeypatch, VALID)
    with _reasoner() as reasoner:
        request = _request(system_instruction="You are a robotics judge.")
        first = reasoner.reason_json(request, ERTemporalAnswer)
        second = reasoner.reason_json(request, ERTemporalAnswer)
    assert first.value == second.value
    assert first.value.completion_frame == "F01" and first.value.failure_frame is None
    assert first.usage is not None
    assert first.usage == Usage(calls=1, input_tokens=0, output_tokens=0, cost_usd=0.0)
    call = rec.calls[0]
    assert call["temperature"] == 0.0 and len(call["image"]) == 2 and call["max_tokens"] == 200
    assert rec.calls[0]["prompt"] == rec.calls[1]["prompt"]  # deterministic request
    prompt = call["prompt"]
    assert prompt.startswith("<vlm n=2>You are a robotics judge.")
    assert "F00 t=0.000s" in prompt and "F01 t=0.500s" in prompt  # labelled, in send order
    assert prompt.index("F00 t=") < prompt.index("F01 t=")
    assert "Which frame first shows" in prompt and "JSON schema" in prompt
    assert rec.loaded == ["/snap/mlx/qwen-vl"]


def test_max_output_tokens_is_bounded_by_the_configured_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_vlm(monkeypatch, VALID)
    with _reasoner(max_new_tokens=64) as reasoner:
        reasoner.reason_json(_request(max_output_tokens=500), ERTemporalAnswer)
        reasoner.reason_json(_request(max_output_tokens=10), ERTemporalAnswer)
    assert [c["max_tokens"] for c in rec.calls] == [64, 10]


def test_fenced_json_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    install_vlm(monkeypatch, f"```json\n{VALID}\n```")
    with _reasoner() as reasoner:
        assert reasoner.reason_json(_request(), ERTemporalAnswer).value.outcome.value == "success"


def test_prose_is_rejected_with_the_api_error_type_and_corrective_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = install_vlm(monkeypatch, "The robot finishes at F01, I think.")
    with _reasoner() as reasoner, pytest.raises(StructuredOutputError) as err:
        reasoner.reason_json(_request(), ERTemporalAnswer, max_retries=1)
    assert err.value.attempts == 2 and len(rec.calls) == 2
    assert err.value.last_raw_output == "The robot finishes at F01, I think."
    assert err.value.validation_errors and "previous answer was invalid" in rec.calls[1]["prompt"]
    assert rec.calls[0]["prompt"] != rec.calls[1]["prompt"]  # greedy: a changed prompt is needed


def test_prose_around_valid_json_is_still_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    install_vlm(monkeypatch, f"Sure! {VALID}")
    with _reasoner() as reasoner, pytest.raises(StructuredOutputError):
        reasoner.reason_json(_request(), ERTemporalAnswer, max_retries=0)


def test_wrong_frame_label_is_rejected_then_corrected_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = json.dumps({"completion_frame": "F09", "failure_frame": None, "outcome": "success"})
    rec = install_vlm(monkeypatch, bad, VALID)
    with _reasoner() as reasoner:
        result = reasoner.reason_json(_request(), ERTemporalAnswer)
    assert result.value.completion_frame == "F01"
    assert "label F09 was not sent" in rec.calls[1]["prompt"]
    assert result.usage is not None and result.usage.calls == 2 and result.usage.cost_usd == 0.0


def test_wrong_frame_label_is_final_when_retries_are_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = json.dumps({"completion_frame": "F09", "failure_frame": None, "outcome": "success"})
    install_vlm(monkeypatch, bad)
    with _reasoner() as reasoner, pytest.raises(StructuredOutputError) as err:
        reasoner.reason_json(_request(), ERTemporalAnswer, max_retries=0)
    assert err.value.attempts == 1
    assert any("F09" in e for e in err.value.validation_errors)


def test_two_view_label_stem_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = json.dumps({"completion_frame": "F01", "failure_frame": None, "outcome": "success"})
    install_vlm(monkeypatch, answer)
    request = _request(frames=(_frame("F00T"), _frame("F01T", 0.5)))
    with _reasoner() as reasoner:
        assert reasoner.reason_json(request, ERTemporalAnswer).value.completion_frame == "F01"


def test_text_only_request_sends_no_images(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_vlm(monkeypatch, '{"completion_time_seconds": 1.5}')
    with _reasoner() as reasoner:
        result = reasoner.reason_json(_request(frames=()), ERMoment)
    assert result.value.completion_time_seconds == 1.5
    assert rec.calls[0]["image"] is None and rec.calls[0]["prompt"].startswith("<vlm n=0>")


def test_documented_bare_list_form_validates_through_the_shared_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_vlm(monkeypatch, '[{"point": [500, 250], "label": "cube"}]')
    with _reasoner() as reasoner:
        points = reasoner.reason_json(_request(), ERPointList).value
    assert [(p.y, p.x, p.label) for p in points.items] == [(500, 250, "cube")]


def test_video_and_tools_are_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = install_vlm(monkeypatch, VALID)
    with _reasoner() as reasoner:
        with pytest.raises(ProviderError, match="video"):
            reasoner.reason_json(_request(frames=(), video=b"mp4"), ERTemporalAnswer)
        with pytest.raises(ProviderError, match="tools"):
            reasoner.reason_json(_request(tools=("code_execution",)), ERTemporalAnswer)
        with pytest.raises(ValueError, match="max_retries"):
            reasoner.reason_json(_request(), ERTemporalAnswer, max_retries=-1)
    assert rec.calls == []


def test_missing_weights_raise_the_typed_unavailable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_vlm(monkeypatch, VALID)

    def missing(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        assert allow_download is False  # never a download by default
        raise ProviderUnavailableError(f"model {model}@{revision} is not in the local cache")

    monkeypatch.setattr(mlx_local, "resolve_local_snapshot", missing)
    with _reasoner() as reasoner, pytest.raises(ProviderUnavailableError, match="not in the local"):
        reasoner.reason_json(_request(), ERTemporalAnswer)


def test_timeout_is_provider_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    install_vlm(monkeypatch, VALID)
    with _reasoner() as reasoner, pytest.raises(ProviderUnavailableError, match="timeout_sec"):
        reasoner.reason_json(_request(), ERTemporalAnswer, timeout_sec=1e-9)


def test_non_vlm_model_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="model_class=vlm"):
        _reasoner(model_class="llm")


def test_importing_the_module_loads_no_heavy_library() -> None:
    code = (
        "import sys, robosearch.providers.local_er, robosearch.providers.factory;"
        "bad = [m for m in ('mlx', 'mlx_vlm', 'mlx_lm', 'torch', 'transformers', 'huggingface_hub')"
        " if m in sys.modules];"
        "print(','.join(bad))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == ""
