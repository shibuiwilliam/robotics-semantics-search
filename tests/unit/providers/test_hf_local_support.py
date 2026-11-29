"""Shared local-provider helpers: JSON extraction, GenerativeMixin retries, PNG, extra, snapshot."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers._extra import extra_bool, extra_float, extra_int, extra_str
from robosearch.providers._generative import (
    Deadline,
    GenerativeMixin,
    build_caption_prompt,
    build_judge_prompt,
    extract_json_object,
)
from robosearch.providers._hf import snapshot as snapshot_mod
from robosearch.providers._images import check_frame, encode_png
from robosearch.providers.base import (
    CaptionRequest,
    JudgeRequest,
    PhysicsFacts,
    ProviderInfo,
    StructuredOutputError,
)
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import Tier
from tests.unit.providers.local_support import install_fake_module

pytestmark = pytest.mark.unit


class Plan(BaseModel):
    lexical_query: str
    max_force_n: float | None = None


class ScriptedLLM(GenerativeMixin):
    """GenerativeMixin over a scripted ``_complete``: records the prompts it received."""

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.images: list[int] = []
        self.schemas: list[Mapping[str, Any] | None] = []

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(provider="ollama", model="m", tier=Tier.LOCAL, task="router_llm")

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:
        del timeout_sec
        self.prompts.append(prompt)
        self.images.append(len(images))
        self.schemas.append(json_schema)
        return self._replies.pop(0)


# ----------------------------------------------------------------------------- JSON extraction
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('Sure!\n```json\n{"a": {"b": [1, 2]}}\n```', '{"a": {"b": [1, 2]}}'),
        ('x {not json} y {"a": "}"} z', '{"a": "}"}'),
        ('{"a": "quote \\" } inside"}', '{"a": "quote \\" } inside"}'),
        ("no braces", None),
        ('{"unterminated": 1', None),
        ("", None),
    ],
)
def test_extract_json_object(text: str, expected: str | None) -> None:
    assert extract_json_object(text) == expected


# ----------------------------------------------------------------------------- structured LLM
def test_generate_json_first_attempt_passes_schema_hint() -> None:
    llm = ScriptedLLM(['{"lexical_query": "grasp", "max_force_n": 40}'])
    result = llm.generate_json("parse it", Plan)
    assert result.value == Plan(lexical_query="grasp", max_force_n=40.0)
    assert result.usage is None
    assert len(llm.prompts) == 1
    assert "parse it" in llm.prompts[0] and "lexical_query" in llm.prompts[0]
    assert llm.schemas[0] is not None and "properties" in llm.schemas[0]


def test_generate_json_retries_with_corrective_prompt() -> None:
    llm = ScriptedLLM(["I cannot do that", '{"max_force_n": 1}', '{"lexical_query": "ok"}'])
    result = llm.generate_json("p", Plan, max_retries=2)
    assert result.value.lexical_query == "ok"
    assert len(llm.prompts) == 3
    assert "previous answer was invalid" in llm.prompts[1]
    assert "I cannot do that" in llm.prompts[1]
    assert "lexical_query" in llm.prompts[2] and "Field required" in llm.prompts[2]


def test_generate_json_exhausted_raises_structured_output_error() -> None:
    llm = ScriptedLLM(["nope", "still nope"])
    with pytest.raises(StructuredOutputError) as err:
        llm.generate_json("p", Plan, max_retries=1)
    assert err.value.attempts == 2
    assert err.value.last_raw_output == "still nope"
    assert err.value.validation_errors


def test_generate_json_zero_retries_is_one_attempt_and_negative_rejected() -> None:
    llm = ScriptedLLM(["bad"])
    with pytest.raises(StructuredOutputError) as err:
        llm.generate_json("p", Plan, max_retries=0)
    assert err.value.attempts == 1
    with pytest.raises(ValueError, match="max_retries"):
        llm.generate_json("p", Plan, max_retries=-1)


def test_provider_errors_propagate_without_retry() -> None:
    class Down(ScriptedLLM):
        def _complete(self, *a: Any, **k: Any) -> str:
            raise ProviderUnavailableError("down")

    llm = Down([])
    with pytest.raises(ProviderUnavailableError):
        llm.generate_json("p", Plan)


# ----------------------------------------------------------------------------- caption / judge
def _frame(value: int = 5) -> NDArray[np.uint8]:
    return np.full((8, 12, 3), value, dtype=np.uint8)


def _facts() -> PhysicsFacts:
    return PhysicsFacts(
        robot_model="franka",
        mjcf_entities=("cube",),
        event_sequence_tokens="CONTACT_START TANGENTIAL_SLIP",
        peak_contact_force_n=42.0,
        task_success=False,
    )


def test_caption_uses_frames_and_facts_and_trims() -> None:
    llm = ScriptedLLM(["  The arm drops the cube.  "])
    request = CaptionRequest(
        frames=(_frame(), _frame(9)), timestamps_sec=(0.0, 0.5), facts=_facts()
    )
    result = llm.caption(request)
    assert result.text == "The arm drops the cube."
    assert result.language == "en" and result.usage is None
    assert llm.images == [2] and llm.schemas == [None]
    prompt = llm.prompts[0]
    for needle in ("franka", "cube", "TANGENTIAL_SLIP", "42.0 N", "task success: no", "0.50s"):
        assert needle in prompt
    assert prompt == build_caption_prompt(request)


def test_caption_japanese_and_empty_output() -> None:
    llm = ScriptedLLM(["ロボットが立方体を掴む", "   "])
    request = CaptionRequest(
        frames=(_frame(),), timestamps_sec=(0.0,), facts=_facts(), language="ja"
    )
    assert "Japanese" in build_caption_prompt(request)
    assert llm.caption(request).language == "ja"
    with pytest.raises(ProviderError, match="empty caption"):
        llm.caption(request)


def test_judge_parses_grade_and_rejects_out_of_range_then_retries() -> None:
    llm = ScriptedLLM(
        ['{"grade": 9, "rationale": "x"}', 'prose {"grade": 3, "rationale": " fine "}']
    )
    request = JudgeRequest(
        query="slip", candidate_caption="slips", facts=_facts(), frames=(_frame(),)
    )
    verdict = llm.judge(request)
    assert verdict.grade == 3 and verdict.rationale == "fine" and verdict.usage is None
    assert llm.images == [1, 1]
    assert "Query: slip" in build_judge_prompt(request)


# ----------------------------------------------------------------------------- misc helpers
def test_deadline() -> None:
    assert Deadline(None).expired() is False and Deadline(None).remaining() is None
    assert Deadline(1e-9).expired() is True
    live = Deadline(60.0)
    assert not live.expired()
    remaining = live.remaining()
    assert remaining is not None and 0.0 < remaining <= 60.0
    with pytest.raises(ValueError):
        Deadline(0.0)


def test_encode_png_roundtrip_header_and_pixels() -> None:
    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    png = encode_png(frame)
    assert png == encode_png(frame)  # deterministic
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks: dict[bytes, bytes] = {}
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind = png[pos + 4 : pos + 8]
        payload = png[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(kind + payload)
        chunks[kind] = chunks.get(kind, b"") + payload
        pos += 12 + length
    width, height, depth, color = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (width, height, depth, color) == (5, 4, 8, 2)
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), dtype=np.uint8).reshape(4, 1 + 15)
    assert (raw[:, 0] == 0).all()
    np.testing.assert_array_equal(raw[:, 1:].reshape(4, 5, 3), frame)


def test_check_frame_rejects_bad_frames() -> None:
    with pytest.raises(ValueError, match="uint8"):
        check_frame(np.zeros((2, 2, 3), dtype=np.float32))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="H, W, 3"):
        check_frame(np.zeros((2, 2), dtype=np.uint8))  # pyright: ignore[reportArgumentType]


def test_extra_accessors() -> None:
    extra: dict[str, object] = {"n": 4, "x": 2.0, "f": 1.5, "b": True, "s": "hi", "bad": True}
    assert extra_int(extra, "n", 1) == 4 and extra_int(extra, "x", 1) == 2
    assert extra_int(extra, "missing", 7) == 7
    assert extra_float(extra, "f", 0.0) == 1.5 and extra_bool(extra, "b", False) is True
    assert extra_str(extra, "s", None) == "hi" and extra_str(extra, "nope", None) is None
    for fn_args in (("f", 1), ("s", 1), ("bad", 1)):
        with pytest.raises(ValueError):
            extra_int(extra, *fn_args)
    with pytest.raises(ValueError, match=">= 1"):
        extra_int({"n": 0}, "n", 1)
    with pytest.raises(ValueError):
        extra_float(extra, "bad", 0.0)
    with pytest.raises(ValueError):
        extra_bool(extra, "s", False)
    with pytest.raises(ValueError):
        extra_str(extra, "n", None)


# ----------------------------------------------------------------------------- snapshot
def _no_cache(**_: object) -> None:
    return None


def test_snapshot_existing_directory_is_returned(tmp_path: Any) -> None:
    assert snapshot_mod.resolve_local_snapshot(str(tmp_path), None) == str(tmp_path)


def test_snapshot_found_in_cache_uses_config_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str | None]] = []

    def fake_try(repo_id: str, filename: str, revision: str | None = None) -> str:
        calls.append((repo_id, filename, revision))
        return "/cache/models--org--m/snapshots/abc/config.json"

    install_fake_module(monkeypatch, "huggingface_hub", try_to_load_from_cache=fake_try)
    assert snapshot_mod.resolve_local_snapshot("org/m", "abc1234") == (
        "/cache/models--org--m/snapshots/abc"
    )
    assert calls == [("org/m", "config.json", "abc1234")]


def test_snapshot_missing_names_model_and_revision_and_never_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_download(**_: object) -> str:
        raise AssertionError("download attempted")

    install_fake_module(
        monkeypatch,
        "huggingface_hub",
        try_to_load_from_cache=_no_cache,
        snapshot_download=no_download,
    )
    with pytest.raises(ProviderUnavailableError) as err:
        snapshot_mod.resolve_local_snapshot("org/m", "abc1234")
    assert "org/m@abc1234" in str(err.value) and "offline" in str(err.value)


def test_snapshot_download_only_when_explicitly_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def download(**kw: Any) -> str:
        seen.update(kw)
        return "/downloaded"

    install_fake_module(
        monkeypatch,
        "huggingface_hub",
        try_to_load_from_cache=_no_cache,
        snapshot_download=download,
    )
    assert snapshot_mod.resolve_local_snapshot("org/m", "abc", allow_download=True) == "/downloaded"
    assert seen == {"repo_id": "org/m", "revision": "abc"}
