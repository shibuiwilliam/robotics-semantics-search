"""Unit tests of the Gemini Batch client (ADR-0023 D-6, P7-F3).

Safety-critical (closure review P7-RV1). Hermetic: a fake batch client replaces ``google-genai``
(never installed here, never imported), the guard runs against tmp dirs with an injected clock,
polling never sleeps and any socket connect fails the test (invariant 13). A paid batch is only
ever "submitted" to the fake.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers import api_guard as ag
from robosearch.providers import gemini_batch as gb
from robosearch.providers.api_guard import ApiGuard, BatchReservationError, Reservation
from robosearch.providers.base import ERFrame, ERRequest
from robosearch.providers.gemini_batch import (
    BatchChunk,
    BatchDryRun,
    BatchError,
    BatchHandle,
    BatchImportError,
    BatchItem,
    BatchJobCreationError,
    BatchJobInfo,
    BatchRunner,
    JobState,
    build_batch_runner,
    generate_content_request,
    plan_chunks,
)
from robosearch.providers.gemini_robotics import (
    GEMINI_PROVIDER,
    GeminiAuthError,
    GeminiModelRetiredError,
    GeminiRequest,
    TokenConfig,
    build_gemini_robotics,
    build_request,
    default_token_config_path,
    load_token_config,
    make_response_payload,
    request_cache_key,
)
from robosearch.schemas.er import ER_MODEL_ID, ERPointList, gemini_response_schema
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderUnavailableError,
)
from robosearch.settings import ProvidersConfig, Settings

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CANARY = "AIzaSyCANARY-never-leak-this-key-0123456789"
PRICE_IN, PRICE_OUT = 1000.0, 3000.0  # USD per Mtok, test numbers only
FACTOR = 0.5
EST_INPUT_TOKENS = 500
JsonDict = dict[str, Any]
POINTS_TEXT = '{"items":[{"y":412,"x":388,"label":"cylinder"}]}'
H72 = 72 * 3600.0


# --------------------------------------------------------------------------- plumbing
@pytest.fixture(autouse=True)
def hermetic(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROBOSEARCH_ALLOW_API"):
        monkeypatch.delenv(name, raising=False)
    hits: list[object] = []

    def _refuse(self: socket.socket, address: object) -> None:
        hits.append(address)
        raise AssertionError(f"network access attempted: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    yield
    assert hits == []


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


class FixedEstimator:
    """Token estimator stub: the estimate is exact and independent of the images."""

    def estimate_input_tokens(self, request: GeminiRequest) -> int:
        return EST_INPUT_TOKENS


def tiny_image(seed: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)


def er_request(
    seed: int = 0, *, frames: int = 1, prompt: str = "Point to the cylinder.", cap: int = 1024
) -> ERRequest:
    return ERRequest(
        prompt=prompt,
        max_output_tokens=cap,
        frames=tuple(
            ERFrame(
                image=tiny_image(seed * 100 + i),
                t_sec=0.5 * i,
                camera="third_person_cam",
                label=f"F{i:02d}",
            )
            for i in range(frames)
        ),
        system_instruction="Be precise. Reply with ONLY the JSON.",
    )


def item_of(seed: int = 0, **kwargs: Any) -> BatchItem:
    request = build_request(er_request(seed, **kwargs), ERPointList, model=ER_MODEL_ID)
    return BatchItem(request=request, schema=ERPointList)


def items_of(count: int) -> list[BatchItem]:
    return [item_of(i, prompt=f"Point to object {i}.") for i in range(count)]


def key_of(item: BatchItem) -> str:
    return request_cache_key(item.request)


def providers_config() -> ProvidersConfig:
    mock: JsonDict = {"tier": "mock", "provider": "mock"}
    api: JsonDict = {
        "tier": "api",
        "provider": GEMINI_PROVIDER,
        "model": ER_MODEL_ID,
        "budget_usd": 100.0,
    }
    return ProvidersConfig.model_validate(
        {
            "text_embed": {**mock, "dims": 8},
            "video_embed": {**mock, "dims": 8},
            "ts_embed": {**mock, "dims": 8},
            "captioner": mock,
            "router_llm": mock,
            "judge": mock,
            "er_bench": api,
            "er_judge": api,
            "er_annotate": api,
            "media_query": api,
        }
    )


def write_prices(tmp_path: Path, *, factor: float | None = FACTOR) -> Path:
    entry: JsonDict = {"input_usd_per_mtok": PRICE_IN, "output_usd_per_mtok": PRICE_OUT}
    if factor is not None:
        entry["batch_factor"] = factor
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "prices.yaml"
    path.write_text(
        json.dumps({"models": {f"{GEMINI_PROVIDER}/{ER_MODEL_ID}": entry}}), encoding="utf-8"
    )
    return path


# --------------------------------------------------------------------------- the fake client
def result_line(
    key: str,
    text: str = POINTS_TEXT,
    *,
    prompt: int = 300,
    candidates: int = 40,
    thoughts: int = 120,
    finish: str = "STOP",
    model_version: str | None = "gemini-robotics-er-2-preview-001",
    camel: bool = True,
) -> JsonDict:
    parts: list[JsonDict] = [{"text": "private reasoning", "thought": True}]
    if text:
        parts.append({"text": text})
    usage_key = "usageMetadata" if camel else "usage_metadata"
    response: JsonDict = {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                ("finishReason" if camel else "finish_reason"): finish,
            }
        ],
        usage_key: {
            ("promptTokenCount" if camel else "prompt_token_count"): prompt,
            ("candidatesTokenCount" if camel else "candidates_token_count"): candidates,
            ("thoughtsTokenCount" if camel else "thoughts_token_count"): thoughts,
        },
    }
    if model_version is not None:
        response["modelVersion" if camel else "model_version"] = model_version
    return {"key": key, "response": response}


Responder = Callable[[str], JsonDict | None]


def jsonl(*rows: JsonDict) -> bytes:
    return b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in rows)


@dataclass
class FakeBatchClient:
    """Records every call in ``order``; ``ledger_types`` snapshots the ledger at each call."""

    ledger_types: Callable[[], list[str]]
    order: list[str] = field(default_factory=list[str])
    snapshots: dict[str, list[list[str]]] = field(default_factory=dict[str, list[list[str]]])
    uploads: dict[str, bytes] = field(default_factory=dict[str, bytes])
    job_files: dict[str, str] = field(default_factory=dict[str, str])
    states: list[str] = field(default_factory=lambda: ["PENDING", "RUNNING", "SUCCEEDED"])
    responder: Responder | None = None
    output_override: bytes | None = None
    no_output: bool = False
    upload_error: Exception | None = None
    create_error: Exception | None = None
    get_errors: list[Exception] = field(default_factory=list[Exception])
    download_error: Exception | None = None
    jobs_created: int = 0
    gets: int = 0
    created_models: list[str] = field(default_factory=list[str])

    def _note(self, name: str) -> None:
        self.order.append(name)
        self.snapshots.setdefault(name, []).append(self.ledger_types())

    def upload_file(self, *, display_name: str, data: bytes) -> str:
        self._note("upload")
        if self.upload_error is not None:
            raise self.upload_error
        name = f"files/in-{len(self.uploads) + 1}"
        self.uploads[name] = data
        return name

    def create_batch(self, *, model: str, file_name: str, display_name: str) -> str:
        self._note("create")
        if self.create_error is not None:
            raise self.create_error
        self.jobs_created += 1
        job = f"batches/job-{self.jobs_created}"
        self.job_files[job] = file_name
        self.created_models.append(model)
        return job

    def get_batch(self, job: str) -> BatchJobInfo:
        self._note("get")
        self.gets += 1
        if self.get_errors:
            raise self.get_errors.pop(0)
        raw = self.states[min(self.gets - 1, len(self.states) - 1)]
        state = JobState(f"JOB_STATE_{raw}") if raw != "WEIRD" else None
        output = None if self.no_output or raw != "SUCCEEDED" else f"files/out-{job[-1]}"
        return BatchJobInfo(job=job, state=state, raw_state=f"JOB_STATE_{raw}", output_file=output)

    def download_file(self, file_name: str) -> bytes:
        self._note("download")
        if self.download_error is not None:
            raise self.download_error
        if self.output_override is not None:
            return self.output_override
        job = "batches/job-" + file_name.rsplit("-", 1)[1]
        sent = self.uploads[self.job_files[job]]
        out: list[JsonDict] = []
        for raw in sent.splitlines():
            key = json.loads(raw)["key"]
            row = self.responder(key) if self.responder is not None else result_line(key)
            if row is not None:
                out.append(row)
        return jsonl(*out)


@dataclass
class Env:
    settings: Settings
    guard: ApiGuard
    client: FakeBatchClient
    runner: BatchRunner
    events: list[tuple[str, dict[str, object]]]
    sleeps: list[float]
    clock: Clock
    factory_calls: list[int]
    tmp_path: Path

    @property
    def ledger(self) -> list[JsonDict]:
        return ledger_rows(self.guard)

    def event_names(self) -> list[str]:
        return [name for name, _ in self.events]


def ledger_rows(guard: ApiGuard) -> list[JsonDict]:
    if not guard.ledger_path.is_file():
        return []
    text = guard.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def rows_of(guard: ApiGuard, kind: str) -> list[JsonDict]:
    return [r for r in ledger_rows(guard) if r.get("type", "usage") == kind]


def cache_files(guard: ApiGuard) -> list[Path]:
    root = guard.cache.directory
    return sorted(root.rglob("*.json")) if root.exists() else []


def make_env(
    tmp_path: Path,
    *,
    allow: bool = True,
    dry_run: bool = False,
    task: str = "er_bench",
    budget: float = 100.0,
    factor: float | None = FACTOR,
    max_chunk_requests: int = 1000,
    max_chunk_bytes: int = 50_000_000,
    validate: Callable[[str, JsonDict], None] | None = None,
    **client_kwargs: Any,
) -> Env:
    clock = Clock()
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workers=1,
        allow_api=allow,
        api_budget_usd=budget,
        GEMINI_API_KEY=CANARY,
    )
    guard = ApiGuard(
        settings,
        providers_config(),
        prices_path=write_prices(tmp_path, factor=factor),
        dry_run=dry_run,
        clock=clock,
    )

    def ledger_types() -> list[str]:
        return [str(r["type"]) for r in ledger_rows(guard)]

    client = FakeBatchClient(ledger_types=ledger_types, **client_kwargs)
    events: list[tuple[str, dict[str, object]]] = []
    sleeps: list[float] = []
    factory_calls: list[int] = []

    def on_event(name: str, payload: Mapping[str, object]) -> None:
        client.order.append(f"event:{name}")
        client.snapshots.setdefault(f"event:{name}", []).append(ledger_types())
        events.append((name, dict(payload)))

    def factory() -> FakeBatchClient:
        factory_calls.append(1)
        return client

    runner = BatchRunner(
        task=task,
        model=ER_MODEL_ID,
        guard=guard,
        settings=settings,
        client_factory=factory,
        estimator=FixedEstimator(),
        on_event=on_event,
        sleep=sleeps.append,
        poll_interval_sec=7.0,
        max_chunk_requests=max_chunk_requests,
        max_chunk_bytes=max_chunk_bytes,
        validate=validate,
    )
    return Env(settings, guard, client, runner, events, sleeps, clock, factory_calls, tmp_path)


def expected_estimate(count: int, cap: int = 1024) -> float:
    one = (EST_INPUT_TOKENS * PRICE_IN + cap * PRICE_OUT) / 1_000_000
    return count * one * FACTOR


def submit_one(env: Env, items: Sequence[BatchItem]) -> BatchHandle:
    handle = env.runner.submit(items)
    assert isinstance(handle, BatchHandle)
    return handle


# =========================================================================== request building
def test_batch_line_is_the_generate_content_form_of_the_same_logical_request() -> None:
    item = item_of(1, frames=2)
    line = gb.batch_line_bytes(key_of(item), item.request)
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    obj = json.loads(line)
    assert set(obj) == {"key", "request"}
    assert obj["key"] == key_of(item)
    request = obj["request"]
    assert set(request) == {"contents", "system_instruction", "generation_config"}
    assert "tools" not in request and "tool_config" not in request
    assert request["system_instruction"] == {
        "parts": [{"text": "Be precise. Reply with ONLY the JSON."}]
    }
    (turn,) = request["contents"]
    assert turn["role"] == "user"
    parts = turn["parts"]
    assert [next(iter(p)) for p in parts] == ["text", "inline_data", "text", "inline_data", "text"]
    assert parts[0]["text"] == "F00 t=0.000s" and parts[2]["text"] == "F01 t=0.500s"
    assert parts[-1]["text"] == "Point to the cylinder."
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert base64.b64decode(parts[1]["inline_data"]["data"]).startswith(b"\x89PNG")
    config = request["generation_config"]
    assert config["response_mime_type"] == "application/json"
    assert config["response_schema"] == gemini_response_schema(ERPointList)
    assert config["max_output_tokens"] == 1024
    assert config["thinking_config"] == {"thinking_level": "low"}


def test_batch_line_without_system_instruction_and_with_video() -> None:
    video = b"\x00\x00\x00\x18ftypmp42" + b"payload" * 10
    request = build_request(
        ERRequest(prompt="When is it done?", max_output_tokens=1024, video=video),
        ERPointList,
        model=ER_MODEL_ID,
    )
    obj = generate_content_request(request)
    assert "system_instruction" not in obj
    parts = obj["contents"][0]["parts"]
    assert [next(iter(p)) for p in parts] == ["inline_data", "text"]
    assert parts[0]["inline_data"]["mime_type"] == "video/mp4"
    assert base64.b64decode(parts[0]["inline_data"]["data"]) == video


def test_batch_line_is_deterministic_and_carries_no_secret_or_path() -> None:
    item = item_of(2, frames=3)
    first = gb.batch_line_bytes(key_of(item), item.request)
    second = gb.batch_line_bytes(key_of(item_of(2, frames=3)), item_of(2, frames=3).request)
    assert first == second
    assert CANARY.encode() not in first and b"/Users" not in first


def test_tools_are_refused_in_a_batch() -> None:
    request = build_request(
        ERRequest(prompt="x", max_output_tokens=8192, tools=("code_execution",)),
        ERPointList,
        model=ER_MODEL_ID,
    )
    with pytest.raises(ValueError, match="tools"):
        generate_content_request(request)


def test_interactive_and_batch_use_the_same_cache_key_for_the_same_logical_request(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    er = er_request(3, frames=2)
    cfg = providers_config().tasks()["er_bench"]
    provider = build_gemini_robotics(
        "er_bench", cfg, env.guard, env.settings, client_factory=lambda: pytest.fail("sent")
    )
    item = BatchItem(request=provider.build_request(er, ERPointList), schema=ERPointList)
    line = json.loads(gb.batch_line_bytes(key_of(item), item.request))
    assert line["key"] == provider.cache_key(er, ERPointList)
    assert line["key"] == request_cache_key(build_request(er, ERPointList, model=ER_MODEL_ID))
    plan = env.runner.plan([item])
    assert plan.chunks[0].keys == (line["key"],)


# =========================================================================== chunking
def test_chunks_are_bounded_by_request_count_and_size_and_keep_order() -> None:
    lines = [
        gb.BatchLine(
            key=f"{i:064x}",
            data=b"x" * 100 + b"\n",
            est_input_tokens=1,
            max_output_tokens=1,
            schema=None,
        )
        for i in range(7)
    ]
    by_count = plan_chunks(lines, max_bytes=10_000, max_requests=3)
    assert [len(c) for c in by_count] == [3, 3, 1]
    by_size = plan_chunks(
        lines, max_bytes=250, max_requests=100
    )  # 101 bytes per line -> 2 per chunk
    assert [len(c) for c in by_size] == [2, 2, 2, 1]
    assert [ln.key for c in by_size for ln in c] == [ln.key for ln in lines]
    assert plan_chunks([], max_bytes=10, max_requests=1) == []
    with pytest.raises(ValueError, match="larger than max_bytes"):
        plan_chunks(lines, max_bytes=50, max_requests=10)  # never silently dropped
    with pytest.raises(ValueError, match="max_requests"):
        plan_chunks(lines, max_bytes=10_000, max_requests=0)


def test_plan_collapses_duplicates_skips_cached_answers_and_splits(tmp_path: Path) -> None:
    env = make_env(tmp_path, max_chunk_requests=2)
    items = items_of(5)
    env.guard.cache.put(key_of(items[0]), make_response_payload(
        text=POINTS_TEXT, input_tokens=1, output_tokens=1))  # fmt: skip
    plan = env.runner.plan([*items, items[1]])  # one duplicate
    assert plan.cached == (key_of(items[0]),)
    assert [len(c.keys) for c in plan.chunks] == [2, 2]
    assert plan.request_count == 4
    assert plan.chunks[0].estimated_cost_usd == pytest.approx(expected_estimate(2))
    assert plan.estimated_cost_usd == pytest.approx(expected_estimate(4))
    assert plan.estimated_output_tokens == 4 * 1024


def test_a_cached_payload_that_no_longer_parses_is_not_a_hit(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    (item,) = items_of(1)
    env.guard.cache.put(key_of(item), make_response_payload(
        text="not json at all", input_tokens=1, output_tokens=1))  # fmt: skip
    assert env.runner.plan([item]).cached == ()


def test_model_mismatch_is_refused(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    other = build_request(er_request(), ERPointList, model="some-other-model")
    with pytest.raises(ValueError, match="model"):
        env.runner.plan([BatchItem(request=other, schema=ERPointList)])


# =========================================================================== refusals
def test_refused_without_the_allow_flag_before_anything_happens(tmp_path: Path) -> None:
    env = make_env(tmp_path, allow=False)
    with pytest.raises(ApiNotAllowedError):
        env.runner.submit(items_of(1))
    with pytest.raises(ApiNotAllowedError):
        env.runner.estimate(items_of(1))
    assert env.client.order == [] and env.factory_calls == []
    assert ledger_rows(env.guard) == [] and env.events == []


def test_refused_for_unconfigured_and_non_api_tasks(tmp_path: Path) -> None:
    env = make_env(tmp_path, task="judge")
    with pytest.raises(ApiNotAllowedError):
        env.runner.submit(items_of(1))
    assert env.client.order == []


def test_no_price_means_no_batch(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    ag_path = env.tmp_path / "prices.yaml"
    ag_path.write_text(json.dumps({"models": {}}), encoding="utf-8")
    fresh = ApiGuard(env.settings, providers_config(), prices_path=ag_path, clock=env.clock)
    runner = BatchRunner(
        task="er_bench", model=ER_MODEL_ID, guard=fresh, settings=env.settings,
        client_factory=lambda: env.client, estimator=FixedEstimator(),
    )  # fmt: skip
    with pytest.raises(ProviderUnavailableError, match="no price configured"):
        runner.submit(items_of(1))
    assert env.client.order == [] and ledger_rows(fresh) == []


def test_ledger_unwritable_means_no_reservation_and_no_job(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    env.guard.ledger_path.mkdir()  # not appendable
    with pytest.raises(ProviderUnavailableError, match="no ledger, no paid call"):
        env.runner.submit(items_of(2))
    assert "upload" not in env.client.order and "create" not in env.client.order
    assert env.client.jobs_created == 0


def test_budget_refusal_happens_before_upload(tmp_path: Path) -> None:
    env = make_env(tmp_path, budget=1.0)  # the 4-request estimate is far above $1
    with pytest.raises(BudgetExceededError):
        env.runner.submit(items_of(4))
    assert "upload" not in env.client.order and env.client.jobs_created == 0
    assert rows_of(env.guard, "reserve") == []


def test_one_active_batch_reservation_per_task(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    submit_one(env, items_of(1))
    uploads_before = len(env.client.uploads)
    with pytest.raises(BatchReservationError, match="already has an active batch reservation"):
        env.runner.submit(items_of(2)[1:])
    assert len(env.client.uploads) == uploads_before  # the second batch was never uploaded


def test_client_is_not_built_for_a_refused_or_dry_or_fully_cached_run(tmp_path: Path) -> None:
    env = make_env(tmp_path, dry_run=True)
    assert isinstance(env.runner.submit(items_of(1)), BatchDryRun)
    assert env.factory_calls == []
    cached = make_env(tmp_path / "c")
    (item,) = items_of(1)
    cached.guard.cache.put(key_of(item), make_response_payload(
        text=POINTS_TEXT, input_tokens=1, output_tokens=1))  # fmt: skip
    assert cached.runner.submit([item]) is None
    assert cached.factory_calls == [] and ledger_rows(cached.guard) == []


# =========================================================================== dry run
def test_dry_run_returns_the_estimate_only(tmp_path: Path) -> None:
    env = make_env(tmp_path, dry_run=True)
    result = env.runner.submit(items_of(3))
    assert isinstance(result, BatchDryRun)
    assert result.task == "er_bench" and result.model == ER_MODEL_ID
    assert result.requests == 3 and result.cached == 0 and result.chunks == 1
    assert result.estimated_input_tokens == 3 * EST_INPUT_TOKENS
    assert result.estimated_output_tokens == 3 * 1024
    assert result.batch_factor == FACTOR
    assert result.estimated_cost_usd == pytest.approx(expected_estimate(3))
    assert result.input_usd_per_mtok == PRICE_IN and result.output_usd_per_mtok == PRICE_OUT
    assert (
        result.prices_digest8
        == hashlib.sha256((tmp_path / "prices.yaml").read_bytes()).hexdigest()[:8]
    )
    assert result.requires_user_confirmation  # about $5 > the $1 rail
    assert env.client.order == [] and env.factory_calls == []
    assert ledger_rows(env.guard) == [] and cache_files(env.guard) == [] and env.events == []
    assert env.guard.dry_run_report().total_calls == 3  # visible in the guard's dry-run report


def test_dry_run_flags_the_confirmation_thresholds(tmp_path: Path) -> None:
    env = make_env(tmp_path, dry_run=True, factor=None)
    big = [item_of(i, prompt=f"p{i}", cap=8192) for i in range(60)]
    result = env.runner.estimate(big)
    assert result.estimated_cost_usd > 1.0 and result.requires_user_confirmation
    assert "est. $" in result.summary() and result.prices_digest8 in result.summary()


def test_estimate_works_on_a_live_guard_without_reserving(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    result = env.runner.estimate(items_of(2))
    assert result.estimated_cost_usd == pytest.approx(expected_estimate(2))
    assert ledger_rows(env.guard) == [] and env.client.order == []


def test_no_batch_factor_means_the_standard_price(tmp_path: Path) -> None:
    env = make_env(tmp_path, dry_run=True, factor=None)
    result = env.runner.estimate(items_of(2))
    assert result.batch_factor == 1.0
    assert result.estimated_cost_usd == pytest.approx(expected_estimate(2) / FACTOR)


# =========================================================================== submit order
def test_reservation_precedes_upload_and_the_job_id_is_written_before_polling(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    assert handle.job == "batches/job-1" and handle.token.job == "batches/job-1"
    assert env.event_names() == ["batch_requested", "batch_job_created"]
    assert env.client.order == [
        "event:batch_requested",
        "upload",
        "create",
        "event:batch_job_created",
    ]
    snaps = env.client.snapshots
    assert snaps["event:batch_requested"] == [[]]  # event first, then the reservation
    assert snaps["upload"] == [["reserve"]]  # a reservation exists before the upload
    assert snaps["create"] == [["reserve"]]
    assert snaps["event:batch_job_created"] == [["reserve"]]  # job id out BEFORE the bind row
    created = dict(env.events)["batch_job_created"]
    assert created["job"] == "batches/job-1" and created["rid"] == handle.rid
    assert created["task"] == "er_bench" and created["requests"] == 2
    requested = dict(env.events)["batch_requested"]
    assert requested["estimated_usd"] == pytest.approx(expected_estimate(2))
    # ... and polling only starts afterwards
    env.runner.wait(handle)
    assert env.client.order.index("event:batch_job_created") < env.client.order.index("get")
    assert env.client.snapshots["get"][0] == ["reserve", "bind"]
    (reserve,) = rows_of(env.guard, "reserve")
    assert reserve["kind"] == "batch" and reserve["est_usd"] == pytest.approx(expected_estimate(2))
    assert rows_of(env.guard, "bind") == [
        {
            "type": "bind",
            "rid": handle.rid,
            "job": handle.job,
            "keys_sha256": gb._keys_digest(handle.keys),  # pyright: ignore[reportPrivateUsage]
        }
    ]
    assert env.client.created_models == [ER_MODEL_ID]


def test_the_uploaded_file_is_the_jsonl_of_the_chunk(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    items = items_of(3)
    submit_one(env, items)
    (data,) = env.client.uploads.values()
    keys = [json.loads(line)["key"] for line in data.splitlines()]
    assert keys == [key_of(i) for i in items]


def test_upload_failure_releases_the_reservation(tmp_path: Path) -> None:
    env = make_env(tmp_path, upload_error=RuntimeError("boom"))
    with pytest.raises(BatchError, match="upload"):
        env.runner.submit(items_of(1))
    assert env.guard.in_flight_usd() == 0.0
    assert env.guard.list_batch_reservations() == []
    assert env.client.jobs_created == 0


def test_create_failure_keeps_the_reservation_because_job_creation_is_not_idempotent(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path, create_error=RuntimeError(f"timeout calling ?key={CANARY}"))
    with pytest.raises(BatchJobCreationError) as caught:
        env.runner.submit(items_of(1))
    assert CANARY not in str(caught.value) and caught.value.__cause__ is None
    assert "batch status" in str(caught.value)
    (info,) = env.guard.list_batch_reservations()  # still held: the job may exist
    assert info.job is None and info.rid == caught.value.rid
    assert env.guard.in_flight_usd() == pytest.approx(expected_estimate(1))
    assert "force=True" in str(caught.value)  # RV1f2: an unbound release must be forced
    with pytest.raises(BatchReservationError, match="not bound to a job"):
        env.runner.release(info.rid)  # the job may exist: an unforced release is refused
    assert env.guard.in_flight_usd() == pytest.approx(expected_estimate(1))
    assert rows_of(env.guard, "settle") == []
    # the orchestrator verifies in the console, finds nothing, and releases it explicitly
    assert env.runner.release(info.rid, force=True) is True
    assert env.guard.list_batch_reservations() == []
    assert env.runner.release(info.rid, force=True) is False


def test_a_failing_manifest_callback_still_binds_the_job(tmp_path: Path) -> None:
    env = make_env(tmp_path)

    def broken(name: str, payload: Mapping[str, object]) -> None:
        if name == "batch_job_created":
            raise OSError("manifest disk full")

    runner = BatchRunner(
        task="er_bench", model=ER_MODEL_ID, guard=env.guard, settings=env.settings,
        client_factory=lambda: env.client, estimator=FixedEstimator(), on_event=broken,
    )  # fmt: skip
    with pytest.raises(OSError, match="manifest"):
        runner.submit(items_of(1))
    (info,) = env.guard.list_batch_reservations()
    assert info.job == "batches/job-1"  # the ledger knows the job although the manifest does not


def test_create_job_refuses_a_token_that_is_not_an_active_reservation(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    chunk = env.runner.plan(items_of(1)).chunks[0]
    settled = env.guard.acquire_batch_reservation("er_bench", 1.0)
    env.guard.settle_batch(settled, force=True)
    with pytest.raises(BatchReservationError, match="not an active"):
        env.runner.create_job(settled, chunk)
    interactive = env.guard.acquire_reservation("er_bench", 1.0)
    with pytest.raises(BatchReservationError, match="not an active"):
        env.runner.create_job(interactive, chunk)
    foreign = env.guard.acquire_batch_reservation("er_judge", 1.0)
    with pytest.raises(BatchReservationError, match="task"):
        env.runner.create_job(foreign, chunk)
    forged = Reservation(rid="f" * 32, task="er_bench", estimated_usd=1.0, kind="batch")
    with pytest.raises(BatchReservationError, match="not an active"):
        env.runner.create_job(forged, chunk)
    assert env.client.order == [] and env.client.uploads == {}


def test_create_job_refuses_an_expired_reservation(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    chunk = env.runner.plan(items_of(1)).chunks[0]
    token = env.guard.acquire_batch_reservation("er_bench", 1.0)
    env.clock.now += H72 + 1
    with pytest.raises(BatchReservationError, match="not an active"):
        env.runner.create_job(token, chunk)
    assert env.client.uploads == {}


def test_create_job_needs_a_reservation_big_enough_for_the_chunk(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    chunk = env.runner.plan(items_of(4)).chunks[0]
    small = env.guard.acquire_batch_reservation("er_bench", chunk.estimated_cost_usd / 2)
    with pytest.raises(BatchReservationError, match="smaller than the chunk"):
        env.runner.create_job(small, chunk)
    assert env.client.uploads == {}


# =========================================================================== polling
def test_wait_polls_until_a_terminal_state_with_the_injected_interval(tmp_path: Path) -> None:
    env = make_env(tmp_path, states=["PENDING", "RUNNING", "RUNNING", "SUCCEEDED"])
    handle = submit_one(env, items_of(1))
    info = env.runner.wait(handle)
    assert info.state is JobState.SUCCEEDED and env.client.gets == 4
    assert env.sleeps == [7.0, 7.0, 7.0]  # between polls, never after the last one


def test_wait_with_max_polls_returns_the_non_terminal_state(tmp_path: Path) -> None:
    env = make_env(tmp_path, states=["PENDING"])
    handle = submit_one(env, items_of(1))
    info = env.runner.wait(handle, max_polls=3)
    assert info.state is JobState.PENDING and env.client.gets == 3
    assert env.runner.collect(handle, max_polls=2) is None  # not finished: nothing imported
    assert rows_of(env.guard, "usage") == [] and env.guard.in_flight_usd() > 0


def test_unknown_states_keep_the_job_polling(tmp_path: Path) -> None:
    env = make_env(tmp_path, states=["WEIRD", "WEIRD", "SUCCEEDED"])
    handle = submit_one(env, items_of(1))
    info = env.runner.wait(handle)
    assert info.state is JobState.SUCCEEDED and env.client.gets == 3


def test_transient_poll_errors_are_tolerated_then_raised(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    env.client.get_errors = [RuntimeError("503"), RuntimeError("503")]
    assert env.runner.wait(handle).state is JobState.SUCCEEDED
    env.client.get_errors = [RuntimeError("down")] * 20
    with pytest.raises(BatchError, match="poll"):
        env.runner.wait(handle)
    assert env.guard.in_flight_usd() > 0  # a polling failure never frees the budget


def test_polling_an_auth_error_stops_at_once_with_the_ai_studio_hint(tmp_path: Path) -> None:
    class Forbidden(Exception):
        code = 403

    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    env.client.get_errors = [Forbidden(f"key {CANARY} rejected")]
    with pytest.raises(GeminiAuthError, match="restrict the API key in AI Studio") as caught:
        env.runner.wait(handle)
    assert CANARY not in str(caught.value)
    assert env.client.gets == 1


def test_wait_and_import_need_the_allow_flag(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    quiet = make_env(tmp_path / "q", allow=False)
    with pytest.raises(ApiNotAllowedError):
        quiet.runner.wait(handle)
    with pytest.raises(ApiNotAllowedError):
        quiet.runner.import_job(
            handle,
            BatchJobInfo(job=handle.job, state=JobState.SUCCEEDED, raw_state="x", output_file="f"),
        )
    assert quiet.client.order == []


# =========================================================================== import
def test_succeeded_job_is_imported_charged_cached_and_settled(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    items = items_of(3)
    handle = submit_one(env, items)
    puts: list[list[str]] = []
    original_put = env.guard.cache.put

    def spy_put(key: str, payload: Mapping[str, Any]) -> None:
        puts.append([str(r["type"]) for r in ledger_rows(env.guard)])
        original_put(key, payload)

    env.guard.cache.put = spy_put  # type: ignore[method-assign]
    report = env.runner.collect(handle)
    assert report is not None
    keys = tuple(key_of(i) for i in items)
    assert report.state is JobState.SUCCEEDED and report.settled
    assert report.answered == keys and report.requeue == ()
    assert report.charged == keys and report.already_charged == ()
    # per key: max(0, (300 prompt x 1000 + (40 + 120) x 3000) / 1e6) x factor
    per_key = (300 * PRICE_IN + 160 * PRICE_OUT) / 1_000_000 * FACTOR
    assert report.charged_usd == pytest.approx(3 * per_key)
    usage = rows_of(env.guard, "usage")
    assert [r["key"] for r in usage] == list(keys)
    for r in usage:
        assert r["batch"] is True and r["job"] == handle.job and r["task"] == "er_bench"
        assert r["cost_usd"] == pytest.approx(per_key) and r["calls"] == 1
        assert (r["input_tokens"], r["output_tokens"]) == (300, 160)
    # D-6 (5): the usage rows are in the ledger BEFORE every cache write, the settle row last
    assert puts == [["reserve", "bind", "usage", "usage", "usage"]] * 3
    assert [r["type"] for r in ledger_rows(env.guard)] == [
        "reserve", "bind", "usage", "usage", "usage", "settle",
    ]  # fmt: skip
    assert env.guard.in_flight_usd() == 0.0
    assert env.guard.spent_usd("er_bench") == pytest.approx(3 * per_key)
    assert env.event_names() == [
        "batch_requested", "batch_job_created", "batch_imported", "batch_settled",
    ]  # fmt: skip
    # the cache holds the shared payload shape (what an interactive call would have stored)
    payload = env.guard.cache.get(keys[0])
    assert payload == make_response_payload(
        text=POINTS_TEXT,
        input_tokens=300,
        output_tokens=40,
        thought_tokens=120,
        served_model_version="gemini-robotics-er-2-preview-001",
    )


def test_a_following_interactive_call_is_a_zero_dollar_cache_hit(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    er = er_request(5, frames=2)
    cfg = providers_config().tasks()["er_bench"]
    provider = build_gemini_robotics(
        "er_bench", cfg, env.guard, env.settings,
        client_factory=lambda: pytest.fail("the interactive client must not be used"),
        estimator=FixedEstimator(),
    )  # fmt: skip
    item = BatchItem(request=provider.build_request(er, ERPointList), schema=ERPointList)
    handle = submit_one(env, [item])
    assert env.runner.collect(handle) is not None
    spent = env.guard.spent_usd()
    ledger_before = ledger_rows(env.guard)
    result = provider.reason_json_detailed(er, ERPointList)
    assert result.cached and result.usage.cost_usd == 0.0 and result.usage.calls == 0
    assert result.request_sha256 == key_of(item)
    assert result.response_text == POINTS_TEXT
    assert (
        result.input_tokens == 300 and result.output_tokens == 40 and result.thought_tokens == 120
    )
    assert env.guard.spent_usd() == spent
    assert ledger_rows(env.guard)[: len(ledger_before)] == ledger_before


def test_items_answered_by_an_earlier_batch_are_not_resubmitted(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    items = items_of(3)
    env.runner.collect(submit_one(env, items[:2]))
    plan = env.runner.plan(items)
    assert plan.cached == (key_of(items[0]), key_of(items[1]))
    assert [len(c.keys) for c in plan.chunks] == [1]


def test_reimporting_after_a_crash_never_charges_twice(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    items = items_of(3)
    handle = submit_one(env, items)
    original_put = env.guard.cache.put
    calls = {"n": 0}

    def crashing_put(key: str, payload: Mapping[str, Any]) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        original_put(key, payload)

    env.guard.cache.put = crashing_put  # type: ignore[method-assign]
    with pytest.raises(BatchImportError, match="cache"):
        env.runner.collect(handle)
    spent_after_crash = env.guard.spent_usd()
    assert len(rows_of(env.guard, "usage")) == 3 and spent_after_crash > 0
    assert rows_of(env.guard, "settle") == []  # NOT settled: the paid answer is not lost
    assert env.guard.in_flight_usd() > 0
    # a new process: fresh guard and runner over the same tmp dir, re-runs the import
    fresh = make_env(tmp_path)
    fresh.client.uploads = dict(env.client.uploads)
    fresh.client.job_files = dict(env.client.job_files)
    resumed = fresh.runner.resume(handle.job, items)
    assert resumed is not None and resumed.rid == handle.rid
    report = fresh.runner.collect(resumed)
    assert report is not None and report.settled
    assert report.charged == () and len(report.already_charged) == 3  # nothing charged twice
    assert report.charged_usd == 0.0
    assert len(rows_of(fresh.guard, "usage")) == 3
    assert fresh.guard.spent_usd() == pytest.approx(spent_after_crash)
    assert len(cache_files(fresh.guard)) == 3  # every answer is cached after the re-run
    assert fresh.guard.in_flight_usd() == 0.0


def test_resume_of_a_settled_job_returns_nothing_and_a_stale_handle_imports_nothing(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    items = items_of(2)
    handle = submit_one(env, items)
    assert env.runner.collect(handle) is not None
    assert env.runner.resume(handle.job, items) is None
    usage_rows = len(rows_of(env.guard, "usage"))
    again = env.runner.import_job(
        handle,
        BatchJobInfo(
            job=handle.job, state=JobState.SUCCEEDED, raw_state="x", output_file="files/out-1"
        ),
    )
    assert again.already_settled and again.charged == () and again.answered == ()
    assert len(rows_of(env.guard, "usage")) == usage_rows
    assert env.client.order.count("download") == 1  # the stale call downloaded nothing


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_terminal_failure_without_results_releases_and_requeues_everything(
    tmp_path: Path, terminal: str
) -> None:
    env = make_env(tmp_path, states=["RUNNING", terminal])
    items = items_of(3)
    handle = submit_one(env, items)
    report = env.runner.collect(handle)
    assert report is not None and report.state is JobState[terminal]
    assert report.settled and report.charged == () and report.answered == ()
    assert report.requeue == tuple(key_of(i) for i in items)
    assert env.guard.in_flight_usd() == 0.0 and env.guard.spent_usd() == 0.0
    assert rows_of(env.guard, "usage") == [] and rows_of(env.guard, "settle") != []
    assert "download" not in env.client.order  # no output file: nothing to fetch
    assert env.guard.list_batch_reservations() == []
    # the re-queue can be reserved as a new batch straight away
    again = env.runner.submit(items)
    assert isinstance(again, BatchHandle)


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_terminal_failure_with_partial_results_imports_them_then_releases(
    tmp_path: Path, terminal: str
) -> None:
    items = items_of(3)
    answered = key_of(items[0])
    env = make_env(tmp_path, states=[terminal])
    handle = submit_one(env, items)
    env.client.output_override = jsonl(result_line(answered))
    # a failed job that still has an output file: the fake exposes one for any state here
    info = BatchJobInfo(
        job=handle.job, state=JobState[terminal], raw_state=f"JOB_STATE_{terminal}",
        output_file="files/out-1",
    )  # fmt: skip
    report = env.runner.import_job(handle, info)
    assert report.answered == (answered,) and report.charged == (answered,)
    assert report.requeue == (key_of(items[1]), key_of(items[2]))
    assert report.settled and env.guard.in_flight_usd() == 0.0
    assert len(rows_of(env.guard, "usage")) == 1
    assert env.guard.cache.get(answered) is not None


def test_failed_download_of_a_failed_jobs_results_does_not_settle(tmp_path: Path) -> None:
    env = make_env(tmp_path, download_error=RuntimeError("503"))
    handle = submit_one(env, items_of(2))
    info = BatchJobInfo(
        job=handle.job,
        state=JobState.FAILED,
        raw_state="JOB_STATE_FAILED",
        output_file="files/out-1",
    )
    with pytest.raises(BatchError, match="download"):
        env.runner.import_job(handle, info)
    assert rows_of(env.guard, "settle") == [] and env.guard.in_flight_usd() > 0


def test_succeeded_job_without_an_output_file_is_an_error_and_is_not_settled(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path, no_output=True)
    handle = submit_one(env, items_of(1))
    with pytest.raises(BatchImportError, match="no output file"):
        env.runner.collect(handle)
    assert rows_of(env.guard, "settle") == [] and env.guard.in_flight_usd() > 0


def test_unfinished_job_cannot_be_imported(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    pending = BatchJobInfo(job=handle.job, state=JobState.RUNNING, raw_state="x", output_file=None)
    with pytest.raises(BatchError, match="not finished"):
        env.runner.import_job(handle, pending)
    assert rows_of(env.guard, "usage") == []


def test_unanswered_errored_invalid_incomplete_and_blocked_keys(tmp_path: Path) -> None:
    items = items_of(7)
    keys = [key_of(i) for i in items]

    def responder(key: str) -> JsonDict | None:
        index = keys.index(key)
        if index == 0:
            return result_line(key)  # answered
        if index == 1:
            return None  # unanswered: absent from the output
        if index == 2:
            return {"key": key, "error": {"code": 500, "message": "internal"}}  # errored
        if index == 3:
            return result_line(key, text="this is prose, not JSON")  # invalid output (billed)
        if index == 4:
            return result_line(key, text='{"items":[', finish="MAX_TOKENS")  # incomplete
        if index == 5:
            row = result_line(key, text="", prompt=300, candidates=0, thoughts=0, finish="SAFETY")
            return row  # blocked, no usage: free
        return result_line(key, camel=False)  # snake_case spelling is accepted too

    env = make_env(tmp_path, responder=responder)
    handle = submit_one(env, items)
    report = env.runner.collect(handle)
    assert report is not None
    assert report.answered == (keys[0], keys[6])
    assert report.missing == (keys[1],)
    assert report.errored == (keys[2],)
    assert report.invalid == (keys[3],)
    assert report.incomplete == (keys[4],)
    assert report.blocked == (keys[5],)
    # the re-queue: unanswered, errored and invalid output (a retry is allowed); NOT incomplete or
    # blocked (a higher cap is a new partition; a safety block is final)
    assert report.requeue == (keys[1], keys[2], keys[3])
    charged = {r["key"] for r in rows_of(env.guard, "usage")}
    assert charged == {keys[0], keys[3], keys[4], keys[5], keys[6]}  # billed answers, not errors
    assert env.guard.cache.get(keys[3]) is None and env.guard.cache.get(keys[4]) is None
    assert env.guard.cache.get(keys[0]) is not None and env.guard.cache.get(keys[6]) is not None
    assert report.settled


def test_a_user_validator_can_reject_an_answer(tmp_path: Path) -> None:
    def validate(key: str, payload: JsonDict) -> None:
        raise ValueError("bad label")

    env = make_env(tmp_path, validate=validate)
    (item,) = items_of(1)
    report = env.runner.collect(submit_one(env, [item]))
    assert report is not None and report.invalid == (key_of(item),) and report.answered == ()
    assert env.guard.cache.get(key_of(item)) is None
    assert len(rows_of(env.guard, "usage")) == 1  # it was billed


def test_zero_usage_answers_are_charged_their_share_of_the_reservation(tmp_path: Path) -> None:
    items = items_of(2)

    def responder(key: str) -> JsonDict | None:
        return result_line(key, prompt=0, candidates=0, thoughts=0)

    env = make_env(tmp_path, responder=responder)
    handle = submit_one(env, items)
    env.runner.collect(handle)
    costs = [r["cost_usd"] for r in rows_of(env.guard, "usage")]
    assert costs == [pytest.approx(expected_estimate(2) / 2)] * 2  # never free


def test_unexpected_and_duplicate_result_lines_and_garbage(tmp_path: Path) -> None:
    items = items_of(1)
    key = key_of(items[0])
    stranger = "e" * 64
    free = result_line(stranger, prompt=0, candidates=0, thoughts=0)  # an UNBILLED stranger
    data = jsonl(result_line(key), result_line(key), free) + b"{not json\n\n"
    env = make_env(tmp_path, output_override=data)
    report = env.runner.collect(submit_one(env, items))
    assert report is not None
    assert report.answered == (key,) and report.unexpected == (stranger,)
    assert report.malformed_lines == 2  # the duplicate and the garbage line
    assert len(rows_of(env.guard, "usage")) == 1  # only the expected key was billed
    assert env.guard.cache.get(stranger) is None and report.settled


def test_over_budget_charge_still_caches_settles_and_then_raises(tmp_path: Path) -> None:
    env = make_env(tmp_path, budget=3.0)
    (item,) = items_of(1)
    handle = submit_one(env, [item])
    env.client.responder = lambda key: result_line(key, prompt=2_000_000, candidates=0, thoughts=0)
    with pytest.raises(BudgetExceededError):
        env.runner.collect(handle)
    assert env.guard.cache.get(key_of(item)) is not None  # the paid answer is kept
    assert rows_of(env.guard, "settle") != [] and env.guard.in_flight_usd() == 0.0
    assert env.guard.spent_usd() == pytest.approx(2_000_000 * PRICE_IN / 1_000_000 * FACTOR)


def test_ledger_unwritable_at_import_charges_nothing_and_caches_nothing(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    env.guard.ledger_path.chmod(0o444)
    try:
        if ag.os.access(env.guard.ledger_path, ag.os.W_OK):
            pytest.skip("running as a user that ignores file modes")
        with pytest.raises(ProviderUnavailableError):
            env.runner.collect(handle)
    finally:
        env.guard.ledger_path.chmod(0o644)
    assert cache_files(env.guard) == []  # no usage row, no free answer
    assert rows_of(env.guard, "usage") == [] and rows_of(env.guard, "settle") == []


def test_run_processes_chunks_one_after_the_other_with_one_reservation_at_a_time(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path, max_chunk_requests=2)
    items = items_of(5)
    report = env.runner.run(items)
    assert [len(r.answered) for r in report.imports] == [2, 2, 1]
    assert report.pending is None and report.unsubmitted_chunks == 0 and report.requeue == ()
    assert env.client.jobs_created == 3
    types = [str(r["type"]) for r in ledger_rows(env.guard)]
    # reserve ... settle, reserve ... settle: never two open reservations at once
    open_now = 0
    for kind in types:
        open_now += {"reserve": 1, "settle": -1}.get(kind, 0)
        assert 0 <= open_now <= 1
    assert env.guard.in_flight_usd() == 0.0 and len(cache_files(env.guard)) == 5
    again = env.runner.run(items)  # everything is cached now: nothing is reserved or submitted
    assert again.imports == () and env.client.jobs_created == 3


def test_run_stops_at_a_job_that_is_not_finished(tmp_path: Path) -> None:
    env = make_env(tmp_path, max_chunk_requests=1, states=["RUNNING"])
    report = env.runner.run(items_of(3), max_polls=2)
    assert report.imports == () and report.pending is not None
    assert report.unsubmitted_chunks == 2  # held back: one active batch reservation per task
    assert env.client.jobs_created == 1


def test_run_in_dry_mode_returns_the_estimate(tmp_path: Path) -> None:
    env = make_env(tmp_path, dry_run=True)
    report = env.runner.run(items_of(2))
    assert report.dry_run is not None and report.dry_run.requests == 2
    assert env.client.order == []


# =========================================================================== status
def test_status_lists_reservations_by_rid_and_job(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    status = env.runner.status()
    (info,) = status.reservations
    assert info.rid == handle.rid and info.job == handle.job and info.task == "er_bench"
    assert info.state == "active" and status.jobs == () and env.client.gets == 0
    refreshed = env.runner.status(refresh=True)
    (job,) = refreshed.jobs
    assert job.job == handle.job and job.rid == handle.rid and job.error is None
    assert job.state == "JOB_STATE_PENDING"
    assert not refreshed.has_problems


def test_status_works_without_the_allow_flag_but_refresh_needs_it(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    quiet = make_env(tmp_path, allow=False)
    assert quiet.runner.status().reservations[0].rid == handle.rid  # ledger only, no API
    with pytest.raises(ApiNotAllowedError):
        quiet.runner.status(refresh=True)


def test_status_reports_unbound_and_expired_unsettled_reservations(tmp_path: Path) -> None:
    env = make_env(tmp_path, create_error=RuntimeError("timeout"))
    with pytest.raises(BatchJobCreationError):
        env.runner.submit(items_of(1))
    status = env.runner.status()
    (info,) = status.reservations
    assert info.job is None and status.unbound == (info,) and status.has_problems
    env.clock.now += H72 + 5
    status = env.runner.status()
    assert [i.flag for i in status.reservations] == ["reservation_expired_unsettled"]
    assert status.expired_unsettled == status.reservations and status.has_problems
    assert "reservation_expired_unsettled" in status.summary()


def test_status_refresh_survives_a_job_that_cannot_be_read(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    submit_one(env, items_of(1))
    env.client.get_errors = [RuntimeError(f"nope {CANARY}")]
    refreshed = env.runner.status(refresh=True)
    (job,) = refreshed.jobs
    assert job.state is None and job.error is not None and CANARY not in job.error


def test_bind_recovery_through_the_runner(tmp_path: Path) -> None:
    env = make_env(tmp_path, create_error=RuntimeError("timeout"))
    with pytest.raises(BatchJobCreationError) as caught:
        env.runner.submit(items_of(2))
    env.runner.bind_recovered(caught.value.rid, "batches/found-in-console")
    (info,) = env.runner.status().reservations
    assert info.job == "batches/found-in-console"
    with pytest.raises(BatchReservationError, match="no unsettled"):
        env.runner.bind_recovered("0" * 32, "batches/x")


# =========================================================================== secrets
def test_the_key_never_reaches_the_ledger_cache_events_or_errors(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    env.runner.collect(handle)
    env.client.create_error = RuntimeError(f"bad request with key={CANARY}")
    env.guard.cache  # noqa: B018
    with pytest.raises(BatchJobCreationError) as caught:
        env.runner.submit(items_of(4)[2:])
    haystack = [
        json.dumps(ledger_rows(env.guard)),
        json.dumps([[n, p] for n, p in env.events], default=str),
        str(caught.value),
        repr(caught.value),
    ]
    haystack += [p.read_text(encoding="utf-8") for p in cache_files(env.guard)]
    haystack += [d.decode("utf-8") for d in env.client.uploads.values()]
    assert all(CANARY not in text for text in haystack)


# =========================================================================== default client
def test_importing_the_module_never_imports_the_sdk() -> None:
    code = (
        "import sys, robosearch.providers, robosearch.providers.gemini_batch;"
        "assert not any(m == 'google.genai' or m.startswith('google.genai.') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)


def test_default_client_needs_a_key_and_the_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", workers=1, allow_api=True)
    with pytest.raises(ProviderUnavailableError, match="GEMINI_API_KEY"):
        gb.default_client_factory(settings, ER_MODEL_ID)()
    keyed = Settings(
        _env_file=None, data_dir=tmp_path / "data", workers=1, allow_api=True, GEMINI_API_KEY=CANARY
    )

    def sdk_missing(name: str) -> ModuleType:
        raise ModuleNotFoundError(f"No module named {name!r}")

    # Deterministic whether or not the SDK is installed: the lazy import is made to fail.
    monkeypatch.setattr(gb, "importlib", SimpleNamespace(import_module=sdk_missing))
    with pytest.raises(ProviderUnavailableError, match="google-genai"):
        gb.default_client_factory(keyed, ER_MODEL_ID)()


def test_default_client_maps_onto_the_sdk_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class Obj:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    class Files:
        def upload(self, **kw: Any) -> Obj:
            calls.append(("files.upload", kw))
            return Obj(name="files/in-1")

        def download(self, **kw: Any) -> bytes:
            calls.append(("files.download", kw))
            return b"payload"

    class Batches:
        def create(self, **kw: Any) -> Obj:
            calls.append(("batches.create", kw))
            return Obj(name="batches/j1")

        def get(self, **kw: Any) -> Obj:
            calls.append(("batches.get", kw))
            return Obj(state=Obj(name="JOB_STATE_SUCCEEDED"), dest=Obj(file_name="files/out-1"))

    class FakeSdkClient:
        files = Files()
        batches = Batches()

        def __init__(self, **kw: Any) -> None:
            calls.append(("Client", {k: v for k, v in kw.items() if k != "api_key"}))
            assert kw["api_key"] == CANARY

    sdk = ModuleType("google.genai")
    sdk.Client = FakeSdkClient  # type: ignore[attr-defined]

    def import_module(name: str) -> ModuleType:
        if name != "google.genai":
            pytest.fail(f"unexpected import {name}")
        return sdk

    fake_importlib = SimpleNamespace(import_module=import_module)
    monkeypatch.setattr(gb, "importlib", fake_importlib)
    keyed = Settings(
        _env_file=None, data_dir=tmp_path / "data", workers=1, allow_api=True, GEMINI_API_KEY=CANARY
    )
    client = gb.default_client_factory(keyed, ER_MODEL_ID)()
    assert client.upload_file(display_name="d", data=b"{}\n") == "files/in-1"
    assert (
        client.create_batch(model=ER_MODEL_ID, file_name="files/in-1", display_name="d")
        == "batches/j1"
    )
    info = client.get_batch("batches/j1")
    assert info.state is JobState.SUCCEEDED and info.output_file == "files/out-1"
    assert client.download_file("files/out-1") == b"payload"
    names = [n for n, _ in calls]
    assert names == ["Client", "files.upload", "batches.create", "batches.get", "files.download"]
    created = dict(calls)["batches.create"]
    assert created["model"] == ER_MODEL_ID and created["src"] == "files/in-1"


def test_build_batch_runner_validates_the_row(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    cfgs = providers_config().tasks()
    runner = build_batch_runner(
        "er_bench", cfgs["er_bench"], env.guard, env.settings, client_factory=lambda: env.client,
        estimator=FixedEstimator(),
    )  # fmt: skip
    assert isinstance(runner, BatchRunner)
    with pytest.raises(ValueError, match="api row"):
        build_batch_runner("judge", cfgs["judge"], env.guard, env.settings)
    with pytest.raises(ValueError, match="cannot serve"):
        build_batch_runner("text_embed", cfgs["er_bench"], env.guard, env.settings)


# =========================================================================== token config file
def test_tokens_yaml_loads_into_the_documented_defaults_and_marks_estimates() -> None:
    path = default_token_config_path()
    assert path == REPO_ROOT / "configs" / "pipeline" / "er" / "tokens.yaml" and path.is_file()
    config = load_token_config(path)
    assert config == TokenConfig()
    assert config.image_tokens(height=240, width=320) == 1075
    assert config.image_tokens(height=480, width=640) == 1075 * 4
    text = path.read_text(encoding="utf-8")
    assert "ESTIMATE" in text and "P7-A5" in text
    value_lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    leaf_lines = [ln for ln in value_lines if ":" in ln and ln.split(":", 1)[1].strip()]
    marks = ("estimate", "MEASURED", "NOT measured")
    assert leaf_lines and all(
        any(m in ln for m in marks) for ln in leaf_lines
    )  # every value is marked


# =========================================================================== mutation checks
def test_mutation_submitting_without_checking_the_reservation_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: ``reservation_active`` always says yes (a forged or settled token gets a job)."""

    def scenario(path: Path) -> None:
        env = make_env(path)
        chunk = env.runner.plan(items_of(1)).chunks[0]
        settled = env.guard.acquire_batch_reservation("er_bench", 5.0)
        env.guard.settle_batch(settled, force=True)
        with pytest.raises(BatchReservationError):
            env.runner.create_job(settled, chunk)
        assert env.client.uploads == {}  # nothing was sent

    scenario(tmp_path / "real")  # passes on the real code

    def always_active(self: ApiGuard, token: Reservation) -> bool:
        return True

    monkeypatch.setattr(ApiGuard, "reservation_active", always_active)
    with pytest.raises(AssertionError):
        scenario(tmp_path / "mutant")


def test_mutation_charging_on_every_import_is_caught_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: the idempotency filter is gone; the crash-and-rerun test must then fail."""

    def scenario(path: Path) -> None:
        env = make_env(path)
        items = items_of(2)
        handle = submit_one(env, items)
        original_put = env.guard.cache.put
        state = {"n": 0}

        def crashing(key: str, payload: Mapping[str, Any]) -> None:
            state["n"] += 1
            if state["n"] == 2:
                raise OSError("crash")
            original_put(key, payload)

        env.guard.cache.put = crashing  # type: ignore[method-assign]
        with pytest.raises(BatchImportError):
            env.runner.collect(handle)
        fresh = make_env(path)
        fresh.client.uploads = dict(env.client.uploads)
        fresh.client.job_files = dict(env.client.job_files)
        resumed = fresh.runner.resume(handle.job, items)
        assert resumed is not None
        fresh.runner.collect(resumed)
        assert len(rows_of(fresh.guard, "usage")) == 2

    scenario(tmp_path / "real")

    def charge_everything(
        state: object, job: str, entries: Sequence[Any]
    ) -> tuple[list[Any], list[str]]:
        return list(entries), []

    monkeypatch.setattr(ag, "_split_uncharged", charge_everything)
    with pytest.raises(AssertionError):
        scenario(tmp_path / "mutant")


def test_default_chunk_limits_are_sane() -> None:
    assert gb.DEFAULT_MAX_CHUNK_BYTES >= 1_000_000
    assert gb.DEFAULT_MAX_CHUNK_REQUESTS >= 1
    assert isinstance(BatchChunk, type)
    assert issubclass(BatchError, Exception)
    assert issubclass(BatchImportError, BatchError) and issubclass(
        BatchJobCreationError, BatchError
    )
    assert not issubclass(BaseModel, BatchError)


# =========================================================================== P7-RV1f fixes
class HttpStatusError(Exception):
    """Duck-typed SDK error with an HTTP ``code``."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def test_a_result_set_that_shares_no_key_with_the_handle_is_charged_but_never_settled(
    tmp_path: Path,
) -> None:
    """Finding 1: items rebuilt from a changed config must not turn a paid batch into a settled,
    unusable one (and the next run must not pay again)."""
    env = make_env(tmp_path)
    original = items_of(3)
    handle = submit_one(env, original)
    wrong = [*items_of(5)[3:], item_of(77, prompt="a changed prompt")]  # other keys entirely
    stale = BatchHandle(
        token=handle.token,
        job=handle.job,
        keys=tuple(key_of(i) for i in wrong),
        schemas={key_of(i): i.schema for i in wrong},
    )
    info = BatchJobInfo(
        job=handle.job,
        state=JobState.SUCCEEDED,
        raw_state="JOB_STATE_SUCCEEDED",
        output_file="files/out-1",
    )
    with pytest.raises(BatchImportError, match="rebuilt"):
        env.runner.import_job(stale, info)
    assert len(rows_of(env.guard, "usage")) == 3  # billed answers ARE charged (idempotently)
    spent = env.guard.spent_usd()
    assert spent > 0
    assert rows_of(env.guard, "settle") == []  # the reservation is kept
    assert env.guard.in_flight_usd() > 0 and cache_files(env.guard) == []
    assert "batch_settled" not in env.event_names()
    # the re-run with the ORIGINAL requests finishes the job and charges nothing twice
    good = env.runner.resume(handle.job, original)
    assert good is not None
    report = env.runner.import_job(good, info)
    assert report.settled and len(report.answered) == 3
    assert report.charged == () and len(report.already_charged) == 3
    assert env.guard.spent_usd() == pytest.approx(spent)
    assert len(cache_files(env.guard)) == 3 and env.guard.in_flight_usd() == 0.0


def test_a_partial_key_overlap_with_a_billed_stranger_is_charged_but_never_settled(
    tmp_path: Path,
) -> None:
    """RV1f2 finding 1: a job bound without a digest and resumed from rebuilt items sharing only
    1 of 3 keys must not settle (the other paid answers would be lost for good)."""
    env = make_env(tmp_path)
    original = items_of(3)
    handle = submit_one(env, original)
    rebuilt = [original[0], item_of(88, prompt="changed A"), item_of(89, prompt="changed B")]
    stale = BatchHandle(
        token=handle.token,
        job=handle.job,
        keys=tuple(key_of(i) for i in rebuilt),
        schemas={key_of(i): i.schema for i in rebuilt},
    )
    info = BatchJobInfo(
        job=handle.job,
        state=JobState.SUCCEEDED,
        raw_state="JOB_STATE_SUCCEEDED",
        output_file="files/out-1",
    )
    with pytest.raises(BatchImportError, match="do not belong"):
        env.runner.import_job(stale, info)
    assert len(rows_of(env.guard, "usage")) == 3  # every billed answer is charged once
    spent = env.guard.spent_usd()
    assert rows_of(env.guard, "settle") == [] and env.guard.in_flight_usd() > 0
    assert cache_files(env.guard) == []  # nothing is cached under the wrong schemas
    assert "batch_settled" not in env.event_names()
    again = env.runner.import_job(
        env.runner.resume(handle.job, original) or stale, info
    )  # the re-run with the ORIGINAL items completes: no double charge
    assert again.settled and len(again.answered) == 3 and again.unexpected == ()
    assert again.charged == () and len(again.already_charged) == 3
    assert env.guard.spent_usd() == pytest.approx(spent)
    assert len(rows_of(env.guard, "usage")) == 3
    assert len(cache_files(env.guard)) == 3 and env.guard.in_flight_usd() == 0.0
    assert env.runner.resume(handle.job, original) is None  # settled now


def test_resume_needs_every_known_digest_to_match(tmp_path: Path) -> None:
    """RV1f2 finding 3: the manifest digest AND the ledger bind digest must both equal the
    rebuilt one (before, a matching ``expected_keys_sha256`` hid a wrong ledger digest)."""
    env = make_env(tmp_path)
    original = items_of(2)
    right = gb._keys_digest([key_of(i) for i in original])  # pyright: ignore[reportPrivateUsage]
    token = env.guard.acquire_batch_reservation("er_bench", 1.0)
    env.guard.bind_batch(token, "batches/odd", keys_sha256="0" * 64)  # the ledger is wrong
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume("batches/odd", original, expected_keys_sha256=right)
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume("batches/odd", original)
    assert rows_of(env.guard, "settle") == []
    good = env.guard.acquire_batch_reservation("er_judge", 1.0)
    env.guard.bind_batch(good, "batches/fine", keys_sha256=right)
    assert env.runner.resume("batches/fine", original, expected_keys_sha256=right) is not None
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume("batches/fine", original, expected_keys_sha256="1" * 64)


def test_bind_of_an_already_bound_job_keeps_token_and_ledger_in_agreement(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    digest = handle.token.keys_sha256
    assert digest is not None
    env.guard.bind_batch(handle.token, handle.job, keys_sha256="9" * 64)
    assert handle.token.keys_sha256 == digest
    assert rows_of(env.guard, "bind")[0]["keys_sha256"] == digest


def test_a_404_on_a_job_read_says_the_job_was_not_found(tmp_path: Path) -> None:
    """RV1f2 finding 5: a 404 of get_batch is as likely a purged job as a retired model."""

    class NotFound(Exception):
        code = 404

    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    env.client.get_errors = [NotFound("no such batch")]
    with pytest.raises(GeminiModelRetiredError, match="not found") as caught:
        env.runner.wait(handle)
    assert "deleted or purged" in str(caught.value)


def test_a_key_with_surrounding_whitespace_is_still_redacted(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    padded = Settings(
        _env_file=None, data_dir=tmp_path / "data2", GEMINI_API_KEY="  padded-secret-value-xyz \n"
    )
    runner = BatchRunner(
        task="er_bench",
        model=ER_MODEL_ID,
        guard=env.guard,
        settings=padded,
        client_factory=lambda: env.client,
        estimator=FixedEstimator(),
    )
    secrets = runner._secrets()  # pyright: ignore[reportPrivateUsage]
    assert "padded-secret-value-xyz" in secrets
    assert "padded-secret-value-xyz" not in gb._scrub(  # pyright: ignore[reportPrivateUsage]
        "boom padded-secret-value-xyz here", secrets
    )


def test_a_handle_with_no_keys_cannot_settle_billed_results(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(2))
    empty = BatchHandle(token=handle.token, job=handle.job, keys=(), schemas={})
    info = BatchJobInfo(
        job=handle.job,
        state=JobState.SUCCEEDED,
        raw_state="JOB_STATE_SUCCEEDED",
        output_file="files/out-1",
    )
    with pytest.raises(BatchImportError):
        env.runner.import_job(empty, info)
    assert rows_of(env.guard, "settle") == [] and len(rows_of(env.guard, "usage")) == 2


def test_resume_refuses_a_key_set_that_differs_from_the_one_the_job_was_created_with(
    tmp_path: Path,
) -> None:
    """Finding 1: the bind row carries the keys digest; resume checks it before any download."""
    env = make_env(tmp_path)
    original = items_of(3)
    handle = submit_one(env, original)
    (created,) = [p for n, p in env.events if n == "batch_job_created"]
    assert rows_of(env.guard, "bind")[0]["keys_sha256"] == created["keys_sha256"]
    downloads = env.client.order.count("download")
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume(handle.job, items_of(4)[1:])  # a different set
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume(handle.job, original[:2])  # a subset is a different set too
    with pytest.raises(BatchImportError, match="not the ones"):
        env.runner.resume(handle.job, original, expected_keys_sha256="0" * 64)  # the manifest's
    assert env.client.order.count("download") == downloads  # refused before any download
    assert rows_of(env.guard, "settle") == [] and env.guard.in_flight_usd() > 0
    reordered = env.runner.resume(handle.job, list(reversed(original)))  # same set, any order
    assert reordered is not None and set(reordered.keys) == set(handle.keys)
    explicit = env.runner.resume(
        handle.job,
        original,
        expected_keys_sha256=created["keys_sha256"],  # type: ignore[arg-type]
    )
    assert explicit is not None


def test_resume_of_a_job_bound_without_a_digest_cannot_check_and_import_still_guards(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path, create_error=RuntimeError("timeout"))
    with pytest.raises(BatchJobCreationError) as caught:
        env.runner.submit(items_of(2))
    env.runner.bind_recovered(caught.value.rid, "batches/job-1")  # recovered: no digest known
    env.client.job_files["batches/job-1"] = "files/in-1"
    wrong = env.runner.resume("batches/job-1", items_of(4)[2:])
    assert wrong is not None  # nothing to compare with ...
    env.client.output_override = jsonl(result_line(key_of(items_of(2)[0])))
    info = BatchJobInfo(
        job="batches/job-1",
        state=JobState.SUCCEEDED,
        raw_state="JOB_STATE_SUCCEEDED",
        output_file="files/out-1",
    )
    with pytest.raises(BatchImportError):  # ... but the import refuses a disjoint result set
        env.runner.import_job(wrong, info)
    assert rows_of(env.guard, "settle") == []


def test_release_of_a_job_bound_reservation_needs_a_terminal_job_or_force(
    tmp_path: Path,
) -> None:
    """Finding 5: a running job is billable, a succeeded one holds paid answers."""
    env = make_env(tmp_path, states=["RUNNING"])
    handle = submit_one(env, items_of(1))
    with pytest.raises(BatchReservationError, match="JOB_STATE_RUNNING"):
        env.runner.release(handle.rid)
    assert rows_of(env.guard, "settle") == [] and env.guard.in_flight_usd() > 0
    env.client.states = ["SUCCEEDED"]
    env.client.gets = 0
    with pytest.raises(BatchReservationError, match="imported"):
        env.runner.release(handle.rid)
    assert rows_of(env.guard, "settle") == []
    env.client.get_errors = [RuntimeError(f"nope {CANARY}")]
    with pytest.raises(BatchError) as unreadable:
        env.runner.release(handle.rid)  # an unreadable state is not a terminal one
    assert CANARY not in str(unreadable.value) and rows_of(env.guard, "settle") == []
    gets = env.client.gets
    assert env.runner.release(handle.rid, force=True) is True  # the user confirmed: no read
    assert env.client.gets == gets
    assert len(rows_of(env.guard, "settle")) == 1
    assert env.event_names()[-1] == "batch_released" and env.events[-1][1]["forced"] is True


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_release_of_a_job_read_as_failed_cancelled_or_expired_settles(
    tmp_path: Path, terminal: str
) -> None:
    env = make_env(tmp_path, states=[terminal])
    handle = submit_one(env, items_of(1))
    assert env.runner.release(handle.rid) is True
    assert env.guard.in_flight_usd() == 0.0 and env.guard.list_batch_reservations() == []
    assert env.events[-1][1]["forced"] is False


def test_the_guard_refuses_a_bare_settle_of_a_job_bound_reservation(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    handle = submit_one(env, items_of(1))
    with pytest.raises(BatchReservationError, match="job_terminal"):
        env.guard.settle_batch(handle.token)
    assert env.guard.in_flight_usd() > 0


def test_400_api_key_invalid_is_an_auth_error_in_every_batch_call(tmp_path: Path) -> None:
    """Finding 4: the service reports a bad key as HTTP 400 API_KEY_INVALID."""
    bad = HttpStatusError("INVALID_ARGUMENT: API key not valid [API_KEY_INVALID]", 400)
    env = make_env(tmp_path, create_error=bad)
    with pytest.raises(GeminiAuthError) as info:
        env.runner.submit(items_of(1))
    assert "restrict the API key" in str(info.value)
    assert env.guard.list_batch_reservations() == []  # a 4xx: the job cannot exist
    polling = make_env(tmp_path / "poll", get_errors=[bad])
    handle = submit_one(polling, items_of(1))
    with pytest.raises(GeminiAuthError):
        polling.runner.wait(handle)
    assert polling.sleeps == []  # not retried
    plain = make_env(tmp_path / "plain", create_error=HttpStatusError("bad schema", 400))
    with pytest.raises(gb.GeminiInvalidRequestError):
        plain.runner.submit(items_of(1))


def test_a_failing_sdk_client_constructor_never_leaks_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: scrubbed message, no ``__cause__`` and no ``__context__``."""

    class ExplodingClient:
        def __init__(self, **kw: Any) -> None:
            raise TypeError(f"bad options key={kw['api_key']}")

    sdk = ModuleType("google.genai")
    sdk.Client = ExplodingClient  # type: ignore[attr-defined]

    def import_module(name: str) -> ModuleType:
        return sdk

    monkeypatch.setattr(gb, "importlib", SimpleNamespace(import_module=import_module))
    keyed = Settings(
        _env_file=None, data_dir=tmp_path / "data", workers=1, allow_api=True, GEMINI_API_KEY=CANARY
    )
    with pytest.raises(ProviderUnavailableError) as info:
        gb.default_client_factory(keyed, ER_MODEL_ID)()
    error = info.value
    assert CANARY not in str(error) and CANARY not in repr(error)
    assert error.__cause__ is None and error.__context__ is None


def test_batch_unknown_failures_stop_the_run_like_the_interactive_ones(tmp_path: Path) -> None:
    """Finding 7: a batch error has no record class, so it must stop the run."""
    from robosearch.providers.gemini_robotics import error_class_of, run_must_stop

    env = make_env(tmp_path, get_errors=[TypeError("odd")] * 6)
    handle = submit_one(env, items_of(1))
    with pytest.raises(BatchError) as info:
        env.runner.wait(handle)
    assert error_class_of(info.value) is None and run_must_stop(info.value)


def test_the_dry_run_prints_the_digest_of_the_table_that_priced_it(tmp_path: Path) -> None:
    """Finding 9: no second file read at call time."""
    env = make_env(tmp_path, dry_run=True)
    prices = tmp_path / "prices.yaml"
    original = hashlib.sha256(prices.read_bytes()).hexdigest()[:8]
    first = env.runner.estimate(items_of(1))
    prices.write_text(prices.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    second = env.runner.estimate(items_of(1))
    assert first.prices_digest8 == second.prices_digest8 == original
