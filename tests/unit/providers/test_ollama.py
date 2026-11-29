"""Ollama provider against ``httpx.MockTransport`` and one real loopback HTTP server."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    Judge,
    JudgeRequest,
    PhysicsFacts,
    StructuredLLM,
    StructuredOutputError,
)
from robosearch.providers.ollama import OllamaGenerator
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from tests.unit.providers.local_support import local_cfg

pytestmark = pytest.mark.unit


class Plan(BaseModel):
    lexical_query: str
    max_force_n: float | None = None


Handler = Callable[[httpx.Request], httpx.Response]


def _chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


def _gen(
    handler: Handler, task: str = "router_llm", *, model: str = "qwen2.5:3b", **extra: Any
) -> OllamaGenerator:
    return OllamaGenerator(
        local_cfg("ollama", model, revision=extra.pop("revision", None), extra=extra),
        task=task,
        transport=httpx.MockTransport(handler),
    )


def _frame(value: int = 9) -> Any:
    return np.full((6, 8, 3), value, dtype=np.uint8)


def _facts() -> PhysicsFacts:
    return PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)


def test_protocols_and_info() -> None:
    gen = _gen(lambda r: _chat("x"), "captioner", revision="q4")
    assert isinstance(gen, Captioner) and isinstance(gen, StructuredLLM) and isinstance(gen, Judge)
    info = gen.info
    assert (info.provider, info.model, info.revision, info.dims) == (
        "ollama",
        "qwen2.5:3b",
        "q4",
        None,
    )
    assert info.task == "captioner" and info.tier.value == "local"


def test_generate_json_request_is_deterministic_and_carries_the_schema() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/api/chat"
        assert str(request.url).startswith("http://127.0.0.1:11434/")
        assert "authorization" not in request.headers
        seen.append(json.loads(request.content))
        return _chat('{"lexical_query": "grasp", "max_force_n": 40}')

    result = _gen(handler, seed=7, max_new_tokens=99).generate_json("parse it", Plan)
    assert result.value == Plan(lexical_query="grasp", max_force_n=40.0)
    body = seen[0]
    assert body["model"] == "qwen2.5:3b" and body["stream"] is False
    assert body["options"] == {"temperature": 0, "seed": 7, "num_predict": 99}
    assert body["format"]["properties"]["lexical_query"]["type"] == "string"
    assert body["messages"] == [{"role": "user", "content": body["messages"][0]["content"]}]
    assert "parse it" in body["messages"][0]["content"]
    assert "images" not in body["messages"][0]


def test_structured_retry_uses_corrective_prompt_then_fails_with_structured_output_error() -> None:
    contents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        contents.append(json.loads(request.content)["messages"][0]["content"])
        return _chat("not json at all")

    with pytest.raises(StructuredOutputError) as err:
        _gen(handler).generate_json("p", Plan, max_retries=2)
    assert err.value.attempts == 3 and len(contents) == 3
    assert "previous answer was invalid" in contents[1]


def test_caption_sends_png_images_and_no_format() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _chat("The arm lifts the cube.")

    request = CaptionRequest(
        frames=(_frame(1), _frame(2)), timestamps_sec=(0.0, 1.0), facts=_facts()
    )
    result = _gen(handler, "captioner").caption(request)
    assert result.text == "The arm lifts the cube." and result.usage is None
    message = seen[0]["messages"][0]
    assert "format" not in seen[0] and len(message["images"]) == 2
    for blob in message["images"]:
        assert base64.b64decode(blob).startswith(b"\x89PNG\r\n\x1a\n")


def test_judge_roundtrip_with_images() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert len(json.loads(request.content)["messages"][0]["images"]) == 1
        return _chat('{"grade": 4, "rationale": "match"}')

    verdict = _gen(handler, "judge").judge(
        JudgeRequest(query="slip", candidate_caption="it slips", frames=(_frame(),))
    )
    assert verdict.grade == 4 and verdict.rationale == "match"


def test_revision_is_appended_as_tag_only_when_model_has_none() -> None:
    names: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        names.append(json.loads(request.content)["model"])
        return _chat("{}")

    class Empty(BaseModel):
        pass

    _gen(handler, model="llama3", revision="8b").generate_json("p", Empty)
    _gen(handler, model="llama3:70b", revision="8b").generate_json("p", Empty)
    assert names == ["llama3:8b", "llama3:70b"]


def test_connection_refused_says_run_ollama_serve() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderUnavailableError, match=r"ollama serve") as err:
        _gen(handler).generate_json("p", Plan)
    assert "11434" in str(err.value) and "ollama pull qwen2.5:3b" in str(err.value)


def test_timeout_is_forwarded_and_reported() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderUnavailableError, match=r"timeout_sec=2\.5"):
        _gen(handler).generate_json("p", Plan, timeout_sec=2.5)
    assert seen[0]["read"] == 2.5 and seen[0]["connect"] == 2.5
    with pytest.raises(ValueError, match="timeout_sec"):
        _gen(handler)._complete("p", [], json_schema=None, timeout_sec=0.0)


def test_default_timeout_applies_without_timeout_sec() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return _chat("{}")

    class Empty(BaseModel):
        pass

    _gen(handler, default_timeout_sec=12).generate_json("p", Empty)
    assert seen[0]["read"] == 12.0 and seen[0]["connect"] == 5.0


@pytest.mark.parametrize(
    ("response", "needle"),
    [
        (httpx.Response(404, json={"error": "model not found"}), "ollama pull"),
        (httpx.Response(500, json={"error": "out of memory"}), "HTTP 500: out of memory"),
        (httpx.Response(502, text="<html>bad gateway</html>"), "non-JSON error body"),
    ],
)
def test_http_errors_are_unavailable_with_short_messages(
    response: httpx.Response, needle: str
) -> None:
    with pytest.raises(ProviderUnavailableError, match=needle):
        _gen(lambda r: response).generate_json("p", Plan)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="oops"),
        httpx.Response(200, json={"no": "message"}),
        httpx.Response(200, json={"message": {"content": 3}}),
        httpx.Response(200, json=[1, 2]),
    ],
)
def test_malformed_success_bodies_raise_provider_error(response: httpx.Response) -> None:
    with pytest.raises(ProviderError):
        _gen(lambda r: response).generate_json("p", Plan)


def test_error_text_is_truncated() -> None:
    big = httpx.Response(500, json={"error": "x" * 5000})
    with pytest.raises(ProviderUnavailableError) as err:
        _gen(lambda r: big).generate_json("p", Plan)
    assert len(str(err.value)) < 400


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434",
        "http://localhost:11434/",
        "http://[::1]:11434",
        "http://127.9.9.9:1",
    ],
)
def test_loopback_urls_are_accepted(url: str) -> None:
    gen = _gen(lambda r: _chat("{}"), base_url=url)
    assert gen._base_url == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    ["http://10.0.0.5:11434", "https://ollama.example.com", "http://0.0.0.0:11434"],
)
def test_remote_hosts_need_explicit_opt_in(url: str) -> None:
    with pytest.raises(ValueError, match="allow_remote"):
        _gen(lambda r: _chat("{}"), base_url=url)
    assert _gen(lambda r: _chat("{}"), base_url=url, allow_remote=True)._base_url == url


@pytest.mark.parametrize(
    "url", ["ftp://127.0.0.1", "127.0.0.1:11434", "http://u:p@127.0.0.1:11434"]
)
def test_malformed_or_credentialed_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        _gen(lambda r: _chat("{}"), base_url=url, allow_remote=True)


def test_bad_extra_and_wrong_provider() -> None:
    with pytest.raises(ValueError):
        _gen(lambda r: _chat("{}"), seed=-1)
    with pytest.raises(ValueError):
        _gen(lambda r: _chat("{}"), default_timeout_sec=0)
    with pytest.raises(ValueError, match="ollama requires"):
        OllamaGenerator(local_cfg("hf_local"), task="router_llm")


def test_close_is_idempotent_and_blocks_reuse() -> None:
    gen = _gen(lambda r: _chat("{}"))

    class Empty(BaseModel):
        pass

    gen.generate_json("p", Empty)
    assert gen._client is not None
    gen.close()
    gen.close()
    assert gen._client is None
    with pytest.raises(ProviderUnavailableError, match="closed"):
        gen.generate_json("p", Empty)
    with _gen(lambda r: _chat("{}")) as other:
        assert other.info.model == "qwen2.5:3b"


def test_unused_client_is_never_created() -> None:
    gen = _gen(lambda r: _chat("{}"))
    assert gen._client is None
    gen.close()


# ----------------------------------------------------------------------------- real loopback server
@pytest.fixture
def loopback_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            received.append(json.loads(self.rfile.read(length)))
            body = json.dumps({"message": {"content": '{"lexical_query": "via http"}'}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_http_roundtrip_over_loopback(
    loopback_server: tuple[str, list[dict[str, Any]]],
) -> None:
    url, received = loopback_server
    gen = OllamaGenerator(
        local_cfg("ollama", "m", revision=None, extra={"base_url": url}), task="router_llm"
    )
    with gen:
        assert gen.generate_json("p", Plan, timeout_sec=10).value.lexical_query == "via http"
    assert received[0]["options"]["temperature"] == 0


def test_real_connection_refused_over_loopback() -> None:
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_port
    server.server_close()  # nothing listens on the port any more
    gen = OllamaGenerator(
        local_cfg("ollama", "m", revision=None, extra={"base_url": f"http://127.0.0.1:{port}"}),
        task="router_llm",
    )
    with gen, pytest.raises(ProviderUnavailableError, match="ollama serve"):
        gen.generate_json("p", Plan, timeout_sec=5)
