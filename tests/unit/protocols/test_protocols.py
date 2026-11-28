"""Fakes of every Protocol satisfy ``isinstance`` and type-check under pyright strict."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from robosearch.index.base import (
    FeedReport,
    IndexBackend,
    IndexBackendFactory,
    RecallChannel,
    RecallRequest,
    ScoredId,
    check_manifest_compatible,
)
from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    EmbedRole,
    ImageTextEmbedder,
    Judge,
    JudgeRequest,
    JudgeVerdict,
    PhysicsFacts,
    Provider,
    ProviderError,
    ProviderInfo,
    ProviderUnavailableError,
    StructuredLLM,
    StructuredOutputError,
    StructuredResult,
    TextEmbedder,
    TSEmbedder,
    TSEmbedderSpec,
    Usage,
    UsageSink,
)
from robosearch.schemas import (
    BudgetExceededError,
    IndexManifest,
    ManifestMismatchError,
    SegmentDocument,
    StorageURI,
    VectorFieldManifest,
)
from robosearch.settings import Tier

from ._helpers import make_segment

pytestmark = pytest.mark.unit

INFO = ProviderInfo(
    provider="mock", model="fake", revision=None, dims=4, tier=Tier.MOCK, task="text_embed"
)


# ------------------------------------------------------------------------------- provider fakes
class FakeTextEmbedder(ClosableProviderMixin):
    info: ProviderInfo = INFO

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        return np.zeros((len(texts), 4), dtype=np.float32)


class FakeImageTextEmbedder:
    info: ProviderInfo = INFO

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        return np.zeros((len(frames), 4), dtype=np.float32)

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        return np.zeros((len(texts), 4), dtype=np.float32)

    def close(self) -> None:
        return None


class FakeTSEmbedder(ClosableProviderMixin):
    @property
    def info(self) -> ProviderInfo:
        return INFO

    @property
    def spec(self) -> TSEmbedderSpec:
        return TSEmbedderSpec(window_len=100, sample_rate_hz=50.0, channels=16)

    def embed_windows(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.zeros((windows.shape[0], 4), dtype=np.float32)


class FakeCaptioner(ClosableProviderMixin):
    info: ProviderInfo = INFO

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        return CaptionResult(text="a robot grasps a box", language=request.language, model=INFO)


class FakeLLM(ClosableProviderMixin):
    info: ProviderInfo = INFO

    def __init__(self, payload: str, sink: UsageSink | None = None) -> None:
        self.payload = payload
        self.sink = sink

    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        total = Usage.zero()
        errors: list[str] = []
        for _ in range(max_retries + 1):
            call = Usage(calls=1, input_tokens=10, output_tokens=5, cost_usd=0.01)
            if self.sink is not None:
                self.sink.check("router_llm", 0.01)  # BEFORE every paid call
                self.sink.record(call, task="router_llm")  # AFTER every paid call
            total = total + call
            try:
                return StructuredResult(schema.model_validate_json(self.payload), total)
            except ValueError as exc:
                errors.append(str(exc))
        raise StructuredOutputError(
            "invalid output",
            attempts=max_retries + 1,
            last_raw_output=self.payload,
            validation_errors=errors,
        )


class FakeJudge(ClosableProviderMixin):
    info: ProviderInfo = INFO

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        return JudgeVerdict(grade=3, rationale=request.query)


class RecordingSink:
    """Fake guard: check() reserves, record() books; both may raise BudgetExceededError."""

    def __init__(self, budget_calls: int | None = None, fail_record_at: int | None = None) -> None:
        self.events: list[str] = []
        self.records: list[tuple[Usage, str]] = []
        self.budget_calls = budget_calls
        self.fail_record_at = fail_record_at

    def check(self, task: str, estimated_cost_usd: float) -> None:
        self.events.append("check")
        if self.budget_calls is not None and len(self.records) >= self.budget_calls:
            raise BudgetExceededError("reservation would exceed the budget")

    def record(self, usage: Usage, *, task: str) -> None:
        self.events.append("record")
        self.records.append((usage, task))
        if self.fail_record_at is not None and len(self.records) == self.fail_record_at:
            raise BudgetExceededError("budget exceeded while recording")


class FakeApiJudge(ClosableProviderMixin):
    """Fake api-tier provider showing the mandatory order: check, call, cache, record."""

    info: ProviderInfo = ProviderInfo(provider="fake_api", model="m", tier=Tier.API, task="judge")

    def __init__(self, sink: RecordingSink) -> None:
        self.sink = sink
        self.cache: dict[str, JudgeVerdict] = {}
        self.network_calls = 0

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        hit = self.cache.get(request.query)
        if hit is not None:
            return hit
        self.sink.check("judge", 0.02)
        self.network_calls += 1
        verdict = JudgeVerdict(grade=4, usage=Usage(calls=1, cost_usd=0.02))
        self.cache[request.query] = verdict  # persist BEFORE record
        assert verdict.usage is not None
        self.sink.record(verdict.usage, task="judge")
        return verdict


def test_embedder_fakes_satisfy_protocols() -> None:
    text: TextEmbedder = FakeTextEmbedder()
    img: ImageTextEmbedder = FakeImageTextEmbedder()
    ts: TSEmbedder = FakeTSEmbedder()
    assert isinstance(text, TextEmbedder) and isinstance(text, Provider)
    assert isinstance(img, ImageTextEmbedder)
    assert isinstance(ts, TSEmbedder)
    assert text.embed_texts(["a", "b"], role="query").shape == (2, 4)
    assert text.embed_texts(["a"]).dtype == np.float32
    frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 3
    assert img.embed_images(frames).shape == (3, 4)
    assert img.embed_texts(["q"], role="query").shape == (1, 4)
    assert ts.embed_windows(np.zeros((5, 100, 16), dtype=np.float32)).shape == (5, 4)
    assert ts.spec.window_len == 100 and ts.spec.sample_rate_hz == 50.0 and ts.spec.channels == 16
    assert text.info.tier is Tier.MOCK and text.info.task == "text_embed"


def test_non_providers_do_not_match() -> None:
    assert not isinstance(object(), Provider)
    assert not isinstance(FakeTextEmbedder(), TSEmbedder)  # no spec / embed_windows
    assert not isinstance(FakeTSEmbedder(), TextEmbedder)
    assert not isinstance(FakeJudge(), Captioner)

    class NoClose:
        info: ProviderInfo = INFO

    assert not isinstance(NoClose(), Provider)  # close() is part of the Protocol


def test_close_and_context_manager() -> None:
    class Tracked(ClosableProviderMixin):
        closed = 0

        def close(self) -> None:
            self.closed += 1

    with Tracked() as t:
        assert t.closed == 0
    assert t.closed == 1
    t.close()  # idempotent by contract of the implementation
    with FakeTextEmbedder() as e:
        assert isinstance(e, Provider)


def test_captioner_and_judge_fakes() -> None:
    cap: Captioner = FakeCaptioner()
    judge: Judge = FakeJudge()
    assert isinstance(cap, Captioner) and isinstance(judge, Judge)
    facts = PhysicsFacts.from_segment(make_segment())
    assert facts.robot_model == "franka_emika_panda"
    assert facts.peak_contact_force_n == pytest.approx(31.2)
    assert facts.task_success is False
    assert facts.event_sequence_tokens.startswith("CONTACT_START")
    req = CaptionRequest(
        frames=(np.zeros((4, 4, 3), dtype=np.uint8),), timestamps_sec=(1.5,), facts=facts
    )
    result = cap.caption(req, timeout_sec=5.0)
    assert result.language == "en" and result.usage is None
    verdict = judge.judge(JudgeRequest(query="slip after spike", candidate_caption="x"))
    assert verdict.grade == 3 and verdict.usage is None
    paid = JudgeVerdict(grade=2, usage=Usage(calls=1, cost_usd=0.02))
    assert paid.usage is not None and paid.usage.calls == 1


def test_caption_request_validation() -> None:
    facts = PhysicsFacts.from_segment(make_segment())
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="at least one frame"):
        CaptionRequest(frames=(), timestamps_sec=(), facts=facts)
    with pytest.raises(ValueError, match="same length"):
        CaptionRequest(frames=(frame,), timestamps_sec=(0.0, 1.0), facts=facts)
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        CaptionRequest(
            frames=(np.zeros((4, 4), dtype=np.uint8),), timestamps_sec=(0.0,), facts=facts
        )
    with pytest.raises(ValueError, match="non-empty"):
        JudgeRequest(query="  ", candidate_caption="x")


def test_caption_request_eq_hash_and_readonly_copy() -> None:
    facts = PhysicsFacts.from_segment(make_segment())
    src = np.zeros((4, 4, 3), dtype=np.uint8)
    req = CaptionRequest(frames=(src,), timestamps_sec=(0.5,), facts=facts)
    other = CaptionRequest(frames=(src,), timestamps_sec=(0.5,), facts=facts)
    assert req == req and req != other  # identity semantics, no ambiguous array ==
    assert len({req, other}) == 2  # hashable
    src[0, 0, 0] = 255  # mutating the caller's array does not leak into the request
    assert req.frames[0][0, 0, 0] == 0
    assert req.frames[0].flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        req.frames[0][0, 0, 0] = 1
    jr = JudgeRequest(query="q", candidate_caption="c", frames=(src,))
    assert jr.frames[0].flags.writeable is False and jr.frames[0][0, 0, 0] == 255
    assert jr != JudgeRequest(query="q", candidate_caption="c", frames=(src,))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
def test_caption_request_rejects_bad_timestamps(bad: float) -> None:
    facts = PhysicsFacts.from_segment(make_segment())
    with pytest.raises(ValueError, match="timestamps_sec"):
        CaptionRequest(
            frames=(np.zeros((4, 4, 3), dtype=np.uint8),), timestamps_sec=(bad,), facts=facts
        )


def test_frames_must_be_uint8() -> None:
    facts = PhysicsFacts.from_segment(make_segment())
    with pytest.raises(ValueError, match="uint8"):
        CaptionRequest(
            frames=cast("tuple[NDArray[np.uint8], ...]", (np.zeros((4, 4, 3), np.float32),)),
            timestamps_sec=(0.0,),
            facts=facts,
        )


def test_caption_result_text_must_be_non_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        CaptionResult(text="  \n", language="en", model=INFO)
    assert CaptionResult(text="ok", language="en", model=INFO).usage is None


@pytest.mark.parametrize("grade", [-1, 5])
def test_judge_grade_range(grade: int) -> None:
    with pytest.raises(ValueError):
        JudgeVerdict(grade=grade)
    assert JudgeVerdict(grade=0).grade == 0
    assert JudgeVerdict(grade=4).grade == 4


class _Plan(BaseModel):
    x: int


def test_structured_llm_fake_usage_and_error() -> None:
    sink = RecordingSink()
    ok: StructuredLLM = FakeLLM('{"x": 3}', sink)
    assert isinstance(ok, StructuredLLM)
    result = ok.generate_json("p", _Plan)
    assert result.value.x == 3
    assert result.usage is not None and result.usage.calls == 1
    assert len(sink.records) == 1 and sink.records[0][1] == "router_llm"

    sink2 = RecordingSink()
    bad = FakeLLM('{"x": "nope"}', sink2)
    with pytest.raises(StructuredOutputError) as ei:
        bad.generate_json("p", _Plan, max_retries=1, timeout_sec=3.0)
    assert ei.value.attempts == 2
    assert ei.value.last_raw_output == '{"x": "nope"}'
    assert len(ei.value.validation_errors) == 2
    assert len(sink2.records) == 2  # every retry recorded


def test_check_before_each_call_aborts_mid_retry() -> None:
    sink = RecordingSink(budget_calls=1)
    assert isinstance(sink, UsageSink)
    bad = FakeLLM('{"x": "nope"}', sink)
    with pytest.raises(BudgetExceededError):
        bad.generate_json("p", _Plan, max_retries=5)
    # attempt 1: check+record; attempt 2: check raises before any paid call
    assert sink.events == ["check", "record", "check"]


def test_cache_is_written_before_record_so_a_raising_record_loses_nothing() -> None:
    sink = RecordingSink(fail_record_at=1)
    judge = FakeApiJudge(sink)
    req = JudgeRequest(query="slip", candidate_caption="c")
    with pytest.raises(BudgetExceededError):
        judge.judge(req)
    assert sink.events == ["check", "record"]
    assert judge.network_calls == 1 and "slip" in judge.cache
    again = judge.judge(req)  # served from cache: no new check, no new paid call
    assert again.grade == 4 and judge.network_calls == 1
    assert sink.events == ["check", "record"]


def test_provider_error_hierarchy() -> None:
    assert issubclass(ProviderUnavailableError, ProviderError)
    assert issubclass(StructuredOutputError, ProviderError)
    assert issubclass(BudgetExceededError, ProviderError)


def test_provider_info_validation() -> None:
    with pytest.raises(ValueError):
        ProviderInfo(provider="", model="m", tier=Tier.LOCAL)
    with pytest.raises(ValueError):
        ProviderInfo(provider="p", model="m", dims=0, tier=Tier.LOCAL)
    assert INFO.revision is None
    assert ProviderInfo(provider="p", model="m", tier=Tier.LOCAL).task is None


def test_ts_embedder_spec_validation() -> None:
    for kwargs in (
        {"window_len": 0, "sample_rate_hz": 50.0, "channels": 16},
        {"window_len": 100, "sample_rate_hz": 0.0, "channels": 16},
        {"window_len": 100, "sample_rate_hz": 50.0, "channels": 0},
        {"window_len": 100, "sample_rate_hz": float("nan"), "channels": 16},
    ):
        with pytest.raises(ValidationError):
            TSEmbedderSpec.model_validate(kwargs)


# ------------------------------------------------------------------------------- usage
def test_usage_arithmetic() -> None:
    a = Usage(calls=1, input_tokens=10, output_tokens=5, cost_usd=0.5)
    b = Usage(calls=2, input_tokens=1, output_tokens=2, cost_usd=0.0, cached=True)
    s = a + b
    assert (s.calls, s.input_tokens, s.output_tokens, s.cost_usd) == (3, 11, 7, 0.5)
    assert s.cached is False
    assert Usage.zero() + a == a  # identity (cached=True is the AND-identity)
    assert (b + Usage.zero()).cached is True
    assert Usage.zero().calls == 0 and Usage.zero().cost_usd == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"calls": -1},
        {"input_tokens": -1},
        {"output_tokens": -1},
        {"cost_usd": -0.01},
        {"cost_usd": float("nan")},
        {"cost_usd": float("inf")},
        {"cached": True, "cost_usd": 0.01},
    ],
)
def test_usage_validation(kwargs: dict[str, float | bool]) -> None:
    with pytest.raises(ValidationError):
        Usage.model_validate(kwargs)


def test_cached_usage_is_free_and_zero_is_identity() -> None:
    cached = Usage(calls=1, input_tokens=3, cached=True)
    assert cached.cost_usd == 0.0
    assert Usage.zero().cached is True  # identity of + (AND over cached)
    assert Usage.zero() + cached == cached
    assert Usage.zero() + Usage.zero() == Usage.zero()


def test_usage_is_frozen() -> None:
    usage = Usage()
    attr = "calls"
    with pytest.raises(ValidationError):
        setattr(usage, attr, 1)


# ------------------------------------------------------------------------------- index fakes
def _manifest(revision: str = "r1") -> IndexManifest:
    return IndexManifest(
        schema_version=1,
        feature_spec_hash="a" * 64,
        vector_fields=(
            VectorFieldManifest(
                field="text_emb", provider="mock", model="fake", revision=revision, dims=4
            ),
        ),
        created_at=datetime(2026, 11, 27, tzinfo=UTC),
        corpus_name="fake",
    )


class FakeIndex:
    def __init__(self, manifest: IndexManifest | None = None) -> None:
        self.docs: dict[str, SegmentDocument] = {}
        self.closed = False
        self._manifest = manifest or _manifest()

    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        n = 0
        for d in docs:
            self.docs[d.segment_id] = d
            n += 1
        return FeedReport(n_docs=n)

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        ids = sorted(self.docs)[: request.k]
        return [ScoredId(segment_id=i, score=1.0) for i in ids]

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        seen: dict[str, SegmentDocument] = {}
        for i in segment_ids:
            if i in self.docs and i not in seen:
                seen[i] = self.docs[i]
        return list(seen.values())

    def delete(self, segment_ids: Sequence[str]) -> int:
        return sum(self.docs.pop(i, None) is not None for i in set(segment_ids))

    def delete_episode(self, episode_id: str) -> int:
        gone = [i for i, d in self.docs.items() if d.episode_id == episode_id]
        return self.delete(gone)

    def manifest(self) -> IndexManifest:
        return self._manifest

    def count(self) -> int:
        return len(self.docs)

    def close(self) -> None:
        self.closed = True


class FakeFactory:
    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> IndexBackend:
        backend = FakeIndex()
        backend.manifest().assert_compatible(manifest)  # cannot be forgotten
        return backend


def test_index_backend_fake_with_recall_request() -> None:
    from robosearch.schemas import ParsedSearchPlan

    backend: IndexBackend = FakeIndex()
    assert isinstance(backend, IndexBackend)
    docs = [make_segment("s2"), make_segment("s1"), make_segment("s3")]
    assert backend.feed(docs).n_docs == 3
    assert backend.count() == 3
    req = RecallRequest(channel=RecallChannel.param_only, k=2, plan=ParsedSearchPlan())
    assert [h.segment_id for h in backend.recall(req)] == ["s1", "s2"]
    assert [d.segment_id for d in backend.fetch(["s2", "nope", "s2", "s1"])] == ["s2", "s1"]
    assert backend.delete(["s1", "s1", "zzz"]) == 1
    assert backend.delete(["s1"]) == 0  # idempotent
    assert backend.delete_episode(docs[0].episode_id) == 2
    assert backend.delete_episode(docs[0].episode_id) == 0
    assert backend.count() == 0
    backend.close()


def test_index_backend_factory_checks_manifest() -> None:
    factory: IndexBackendFactory = FakeFactory()
    assert isinstance(factory, IndexBackendFactory)
    backend = factory("file:///tmp/idx", _manifest(), create=True)
    assert isinstance(backend, IndexBackend)
    with pytest.raises(ManifestMismatchError, match="revision"):
        factory("file:///tmp/idx", _manifest("r2"))


def test_check_manifest_compatible() -> None:
    check_manifest_compatible(FakeIndex(), _manifest())
    with pytest.raises(ManifestMismatchError, match="revision"):
        check_manifest_compatible(FakeIndex(), _manifest("r2"))
