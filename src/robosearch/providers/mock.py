"""Deterministic, network-free mock providers (CLAUDE.md sections 2.2, 4.5; invariants 9, 11, 13).

Every ``mock`` tier provider is built from ``numpy`` and the standard library only: importing this
module never imports torch, transformers or mujoco, and nothing here touches the network or the
filesystem. All classes are stateless (caches are immutable, process-wide and thread-safe), so
they are safe to call from any number of threads and ``close()`` is an idempotent no-op.

Determinism: hashing uses ``hashlib.sha256`` (never Python's salted ``hash()``) and projections
use explicit ``np.random.default_rng(<constant>)`` generators (invariant 9), so the same input
yields byte-identical output in every process and on every run.

Output contract (``providers/base.py``): embedders return ``(N, D)`` float32 C-contiguous rows that
are L2-normalised; degenerate input (empty text, all-black frame, constant window) gives a ZERO
row, never NaN.

None of the embeddings is semantic. They only exist so the pipeline, index and search layers can
be exercised end to end in hermetic tests:

* text: hashed bag of words, so texts sharing tokens have a positive cosine (in expectation;
  sign-hashing collisions can cancel at tiny ``dims``), which lets integration tests exercise
  lexical-ish dense retrieval;
* image/text: image and text vectors live in the same dimension but are NOT aligned.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from robosearch.providers.base import (
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    EmbedRole,
    JudgeRequest,
    JudgeVerdict,
    PhysicsFacts,
    Provider,
    ProviderInfo,
    StructuredOutputError,
    StructuredResult,
    TSEmbedderSpec,
)
from robosearch.providers.mock_er import (
    ERMockOracle,
    MockEmbodiedReasoner,
    MockERAgent,
    MockERCaptioner,
    MockERJudge,
    NoiseSpec,
    provider_error_class_extra,
)
from robosearch.providers.mock_policy import build_mock_policy_generator
from robosearch.settings import (
    ER_API_TASKS,
    ER_LOCAL_TASKS,
    ProvidersConfig,
    ProviderTaskConfig,
    Tier,
)

__all__ = [
    "MockCaptioner",
    "MockImageTextEmbedder",
    "MockJudge",
    "MockStructuredLLM",
    "MockTSEmbedder",
    "MockTextEmbedder",
    "build_mock_provider",
    "build_mock_providers",
]

_MOCK: Final = "mock"
_EPS: Final = 1e-12

_IMAGE_PROJECTION_SEED: Final = 20_240_611
_TS_PROJECTION_SEED: Final = 20_240_612

_GRID: Final = 4  # frame statistics are taken on a 4x4 grid
_TS_BANDS: Final = 8  # equal-width FFT magnitude bands (DC excluded) kept per channel
_TS_FEATURES_PER_CHANNEL: Final = 4 + _TS_BANDS  # mean, std, min, max, band magnitudes

# CJK runs: kana (incl. the prolonged sound mark), CJK extension A, unified ideographs, half-width
# katakana. Hangul is deliberately not covered (the project is JA + EN).
_CJK_RUN: Final = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]+")
_EDGE_PUNCT: Final = (
    ".,;:!?()[]{}<>\"'`*_-/\\|~^=+#@$%&\u3001\u3002\uff01\uff1f\u300c\u300d\u300e\u300f"
)


# ----------------------------------------------------------------------------- helpers
def _info(task: str, dims: int | None = None) -> ProviderInfo:
    return ProviderInfo(
        provider=_MOCK,
        model=_MOCK,
        revision=_MOCK,
        dims=dims,
        tier=Tier.MOCK,
        task=task,
    )


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_dims(dims: int) -> int:
    """``dims`` must be an int >= 1 (bool and non-int are ``TypeError``, ``dims < 1`` is
    ``ValueError``)."""
    if not _is_plain_int(dims):
        raise TypeError(f"dims must be an int, got {dims!r}")
    if dims < 1:
        raise ValueError(f"dims must be a positive integer (>= 1), got {dims}")
    return dims


def _l2_rows(x: NDArray[np.float64]) -> NDArray[np.float32]:
    """L2-normalise rows to float32; rows with (numerically) zero norm become exact zero rows."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    ok = norms > _EPS
    out = np.where(ok, x / np.where(ok, norms, 1.0), 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _text_features(text: str) -> list[str]:
    """Features of one text: NFKC-casefolded whitespace tokens plus CJK character bigrams.

    Each token (edge punctuation stripped) yields a ``w:`` feature. Every CJK run inside a token
    additionally yields ``b:`` bigrams (``u:`` unigram for a single-character run) so that
    Japanese text, which has no spaces, still produces overlapping signal. Duplicates are kept
    (term frequency). Returns ``[]`` for empty or whitespace-only text.
    """
    features: list[str] = []
    for raw in unicodedata.normalize("NFKC", text).casefold().split():
        token = raw.strip(_EDGE_PUNCT)
        if not token:
            continue
        features.append("w:" + token)
        for run in _CJK_RUN.findall(token):
            if len(run) == 1:
                features.append("u:" + run)
            else:
                features.extend("b:" + run[i : i + 2] for i in range(len(run) - 1))
    return features


@lru_cache(maxsize=1 << 16)
def _feature_slot(feature: str, dims: int) -> tuple[int, int]:
    """Stable (index, sign) of a feature: derived from sha256, never from salted ``hash()``."""
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % dims, 1 if digest[8] & 1 else -1


def _hashed_bow(texts: Sequence[str], dims: int) -> NDArray[np.float32]:
    untyped: object = texts  # a bare str is a Sequence[str] of characters: reject it explicitly
    if isinstance(untyped, str):
        raise TypeError("texts must be a sequence of str, not a single str")
    out = np.zeros((len(texts), dims), dtype=np.float64)
    for row, text in enumerate(texts):
        for feature in _text_features(text):
            idx, sign = _feature_slot(feature, dims)
            out[row, idx] += sign
    return _l2_rows(out)


@lru_cache(maxsize=32)
def _projection(seed: int, n_in: int, dims: int) -> NDArray[np.float64]:
    """Fixed seeded Gaussian projection ``(n_in, dims)``, read-only and shared across threads."""
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n_in, dims)) / np.sqrt(dims)
    matrix.setflags(write=False)
    return matrix


# ----------------------------------------------------------------------------- embedders
class MockTextEmbedder(ClosableProviderMixin):
    """Hashed bag-of-words text embedder (``text_embed``).

    Tokens are whitespace-separated, NFKC-casefolded; CJK runs additionally contribute character
    bigrams (see :func:`_text_features`). Each feature is sign-hashed (sha256) into one of
    ``dims`` buckets, the count vector is L2-normalised. Identical texts give identical vectors;
    texts sharing tokens have a positive cosine (in expectation), disjoint texts are near
    orthogonal. Empty or whitespace-only text gives a zero row. ``role`` is accepted and ignored
    (the mock has no query/document prefixes).
    """

    def __init__(self, dims: int, *, task: str = "text_embed") -> None:
        self._info = _info(task, _check_dims(dims))
        self._dims = dims

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        del role  # documented: the mock ignores the query/document role
        return _hashed_bow(texts, self._dims)


def _grid_bounds(n: int) -> list[tuple[int, int]]:
    """Non-empty ``[start, end)`` spans splitting ``n >= 1`` pixels into ``_GRID`` cells."""
    edges = [(i * n) // _GRID for i in range(_GRID + 1)]
    return [(edges[i], max(edges[i + 1], edges[i] + 1)) for i in range(_GRID)]


def _frame_features(frame: NDArray[np.uint8]) -> NDArray[np.float64]:
    if frame.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError(f"frames must be (H, W, 3), got {frame.shape}")
    rows = _grid_bounds(frame.shape[0])
    cols = _grid_bounds(frame.shape[1])
    cells = [
        frame[r0:r1, c0:c1].reshape(-1, 3).mean(axis=0, dtype=np.float64)
        for r0, r1 in rows
        for c0, c1 in cols
    ]  # 16 x (3,) mean colours
    global_std = frame.reshape(-1, 3).std(axis=0, dtype=np.float64)
    return np.concatenate([np.concatenate(cells), global_std]) / 255.0  # shape: (_GRID**2*3 + 3,)


class MockImageTextEmbedder(ClosableProviderMixin):
    """Joint image/text mock embedder (``video_embed``).

    ``embed_images``: mean colour per 4x4 grid cell plus global per-channel std, mapped by a fixed
    seeded Gaussian projection to ``dims`` and L2-normalised (an all-black frame gives a zero
    row). ``embed_texts``: the same hashed bag-of-words as :class:`MockTextEmbedder` in the same
    ``dims``. Image and text vectors share a dimension but are NOT semantically aligned: do not
    expect a caption to score highly against its own frame.
    """

    def __init__(self, dims: int, *, task: str = "video_embed") -> None:
        self._info = _info(task, _check_dims(dims))
        self._dims = dims

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        n_in = _GRID * _GRID * 3 + 3
        if len(frames) == 0:
            return np.zeros((0, self._dims), dtype=np.float32)
        feats = np.stack([_frame_features(f) for f in frames])  # shape: (N, 51)
        projected = feats @ _projection(_IMAGE_PROJECTION_SEED, n_in, self._dims)
        return _l2_rows(projected)

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        del role
        return _hashed_bow(texts, self._dims)


class MockTSEmbedder(ClosableProviderMixin):
    """Smooth hand-crafted time-series embedder (``ts_embed``).

    Per channel: signed-log of mean, std, min, max, plus the normalised spectral shape (mean FFT
    magnitude of the demeaned window in eight equal-width bands between DC and Nyquist, divided
    by their sum), so different dominant frequencies land in different features. Features are
    centred across the feature axis (removes the large common positive component so unrelated
    waveforms are not all near-parallel), mapped by a fixed seeded random projection to ``dims``
    and L2-normalised. The map is continuous, so a tiny
    perturbation of a window keeps cosine ~1, while different waveforms differ. A window whose
    every channel is exactly constant is degenerate and yields a zero row.
    """

    def __init__(
        self,
        dims: int,
        *,
        window_len: int = 100,
        sample_rate_hz: float = 50.0,
        channels: int = 16,
        task: str = "ts_embed",
    ) -> None:
        self._info = _info(task, _check_dims(dims))
        self._dims = dims
        self._spec = TSEmbedderSpec(
            window_len=window_len, sample_rate_hz=sample_rate_hz, channels=channels
        )

    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def spec(self) -> TSEmbedderSpec:
        return self._spec

    def embed_windows(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        spec = self._spec
        x = np.asarray(windows, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != (spec.window_len, spec.channels):
            raise ValueError(
                f"windows must have shape (N, {spec.window_len}, {spec.channels}), "
                f"got {tuple(x.shape)}"
            )
        if not np.isfinite(x).all():
            raise ValueError("windows contain NaN or inf")
        n = x.shape[0]
        if n == 0:
            return np.zeros((0, self._dims), dtype=np.float32)
        mean = x.mean(axis=1)  # shape: (N, C)
        std = x.std(axis=1)
        lo = x.min(axis=1)
        hi = x.max(axis=1)
        mags = np.abs(np.fft.rfft(x - mean[:, None, :], axis=1)) / spec.window_len
        n_bins = mags.shape[1] - 1  # non-DC bins, 1..T//2
        edges = [1 + (i * n_bins) // _TS_BANDS for i in range(_TS_BANDS + 1)]
        bands = np.zeros((n, _TS_BANDS, spec.channels), dtype=np.float64)
        for i in range(_TS_BANDS):
            lo_bin = edges[i]
            hi_bin = max(edges[i + 1], lo_bin + 1)
            if lo_bin <= n_bins:
                bands[:, i, :] = mags[:, lo_bin : min(hi_bin, n_bins + 1), :].mean(axis=1)
        shape = bands / (bands.sum(axis=1, keepdims=True) + 1e-12)  # spectral shape, sums to <= 1
        stats = np.stack([mean, std, lo, hi], axis=1)  # shape: (N, 4, C)
        feats = np.concatenate([np.sign(stats) * np.log1p(np.abs(stats)), shape], axis=1)
        # shape: (N, 12, C) -> (N, C * 12)
        compressed = feats.transpose(0, 2, 1).reshape(n, spec.channels * _TS_FEATURES_PER_CHANNEL)
        compressed -= compressed.mean(axis=1, keepdims=True)
        n_in = compressed.shape[1]
        out = _l2_rows(compressed @ _projection(_TS_PROJECTION_SEED, n_in, self._dims))
        degenerate = (hi == lo).all(axis=1)
        out[degenerate] = 0.0
        return out


# ----------------------------------------------------------------------------- captioner
def _event_words(tokens: str) -> str:
    return " ".join(t.replace("_", " ").lower() for t in tokens.split())


class MockCaptioner(ClosableProviderMixin):
    """Deterministic template captioner (``captioner``): English (``en``) or Japanese (``ja``).

    The caption restates every :class:`PhysicsFacts` field, so it is trivially consistent with
    them. Languages other than ``en``/``ja`` raise ``ValueError`` (loud, never a silent
    fallback). ``timeout_sec`` is accepted and ignored; ``usage`` is always ``None``.
    """

    def __init__(self, *, task: str = "captioner") -> None:
        self._info = _info(task)

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        del timeout_sec
        lang = request.language.lower()
        facts = request.facts
        n_frames = len(request.frames)
        if lang.startswith("en"):
            text = self._en(facts, n_frames)
            language = "en"
        elif lang.startswith("ja"):
            text = self._ja(facts, n_frames)
            language = "ja"
        else:
            raise ValueError(f"MockCaptioner supports 'en' and 'ja', got {request.language!r}")
        return CaptionResult(text=text, language=language, model=self._info, usage=None)

    @staticmethod
    def _en(facts: PhysicsFacts, n_frames: int) -> str:
        entities = ", ".join(facts.mjcf_entities) if facts.mjcf_entities else "no listed objects"
        events = _event_words(facts.event_sequence_tokens) or "no events"
        outcome = "succeeded" if facts.task_success else "failed"
        return (
            f"The {facts.robot_model} robot interacts with {entities}. "
            f"Events: {events}. Peak contact force {facts.peak_contact_force_n:.1f} N. "
            f"The task {outcome} (summarised from {n_frames} keyframes)."
        )

    @staticmethod
    def _ja(facts: PhysicsFacts, n_frames: int) -> str:
        entities = "、".join(facts.mjcf_entities) if facts.mjcf_entities else "対象物なし"
        events = _event_words(facts.event_sequence_tokens) or "イベントなし"
        outcome = "成功" if facts.task_success else "失敗"
        return (
            f"ロボット{facts.robot_model}が{entities}を操作する。"
            f"イベント: {events}。最大接触力は{facts.peak_contact_force_n:.1f} N。"
            f"タスクは{outcome}した\uff08{n_frames}枚のキーフレームから要約\uff09。"
        )


# ----------------------------------------------------------------------------- structured LLM
class MockStructuredLLM(ClosableProviderMixin):
    """Schema-validating mock LLM (``router_llm`` / ``router_llm_fallback``).

    With a ``responder(prompt, schema) -> BaseModel`` the output is re-validated against the
    requested schema and wrapped in ``StructuredResult(usage=None)``; an invalid output raises
    :class:`StructuredOutputError` (``attempts=1``). Without a responder it returns ``schema()``
    when every field has a default, else raises :class:`StructuredOutputError`. ``max_retries``
    and ``timeout_sec`` are accepted and ignored (the mock makes exactly one attempt).
    """

    def __init__(
        self,
        responder: Callable[[str, type[BaseModel]], BaseModel] | None = None,
        *,
        task: str = "router_llm",
    ) -> None:
        self._info = _info(task)
        self._responder = responder

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del max_retries, timeout_sec
        if self._responder is None:
            try:
                return StructuredResult(value=schema(), usage=None)
            except ValidationError as exc:
                raise StructuredOutputError(
                    f"MockStructuredLLM has no responder and {schema.__name__} has required "
                    "fields, so no default instance exists; pass a responder",
                    attempts=1,
                    validation_errors=[str(e["msg"]) for e in exc.errors()],
                ) from exc
        produced = self._responder(prompt, schema)
        try:
            value = schema.model_validate(produced.model_dump())
        except ValidationError as exc:
            raise StructuredOutputError(
                f"MockStructuredLLM responder output does not validate against {schema.__name__}",
                attempts=1,
                last_raw_output=repr(produced),
                validation_errors=[str(e["msg"]) for e in exc.errors()],
            ) from exc
        return StructuredResult(value=value, usage=None)


# ----------------------------------------------------------------------------- judge
_JUDGE_BUCKETS: Final = ((0.30, 4), (0.15, 3), (0.05, 2))  # (min Jaccard, grade); >0 -> 1; 0 -> 0


def _judge_tokens(text: str) -> frozenset[str]:
    return frozenset(_text_features(text.replace("_", " ")))


class MockJudge(ClosableProviderMixin):
    """Word-overlap relevance judge (``judge``): grade 0..4 from Jaccard buckets.

    Compares the query's token set (whitespace tokens + CJK bigrams) with the candidate caption
    plus facts (robot, entities, event tokens, outcome). Jaccard 0 -> 0, (0, .05) -> 1,
    [.05, .15) -> 2, [.15, .30) -> 3, >= .30 -> 4. Deterministic; ``usage`` is ``None``.
    ``JudgeRequest.prompt`` (rubric / answer-format instructions) is deliberately ignored: it is
    instruction text, not evidence, and would only add overlap noise.
    """

    def __init__(self, *, task: str = "judge") -> None:
        self._info = _info(task)

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        del timeout_sec
        parts = [request.candidate_caption]
        if request.facts is not None:
            f = request.facts
            parts.extend(
                [
                    f.robot_model,
                    " ".join(f.mjcf_entities),
                    f.event_sequence_tokens,
                    "success" if f.task_success else "failure",
                ]
            )
        query = _judge_tokens(request.query)
        candidate = _judge_tokens(" ".join(parts))
        union = query | candidate
        shared = query & candidate
        jaccard = len(shared) / len(union) if union else 0.0
        grade = 0
        if jaccard > 0.0:
            grade = 1
            for threshold, bucket in _JUDGE_BUCKETS:
                if jaccard >= threshold:
                    grade = bucket
                    break
        rationale = (
            f"mock word overlap: {len(shared)} shared of {len(union)} (jaccard {jaccard:.3f})"
        )
        return JudgeVerdict(grade=grade, rationale=rationale, usage=None)


# ----------------------------------------------------------------------------- factory
def _extra_number(extra: Mapping[str, object], key: str, default: float) -> float:
    value = extra.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"extra.{key} must be a number, got {value!r}")
    return float(value)


def _extra_int(extra: Mapping[str, object], key: str, default: int) -> int:
    """Integer-valued ``extra`` entry: ints and integral floats (``20.0``) pass; bools, strings and
    fractional/non-finite floats raise ``ValueError`` instead of being silently truncated."""
    raw = extra.get(key, default)
    if isinstance(raw, int) and _is_plain_int(raw):
        return raw
    value = _extra_number(extra, key, default)  # rejects bool / non-numbers
    if not value.is_integer():
        raise ValueError(f"extra.{key} must be an integer, got {raw!r}")
    return int(value)


_ER_MOCK_TASKS: Final = frozenset((*ER_API_TASKS, *ER_LOCAL_TASKS))


def _build_er_mock(
    task: str, cfg: ProviderTaskConfig, oracle: ERMockOracle | None
) -> MockEmbodiedReasoner:
    """The ER mock of ``task``: ``er_judge`` is also a :class:`Judge`, ``er_annotate`` also a
    :class:`Captioner`, ``er_agent`` also an :class:`ERAgentReasoner` (:class:`MockERAgent`;
    extra keys ``max_attempts``, ``search_calls``, ``strict_signatures``, ``invalid_call_every``,
    ``provider_error_every``, ``provider_error_class`` as in the factory); every one is an
    :class:`EmbodiedReasoner`.

    Optional ``extra`` keys: ``seed`` (int >= 0) and ``noise`` (a mapping of :class:`NoiseSpec`
    fields). The ``oracle`` can only be injected in code (L3 or a test passes it in).
    """
    seed = _extra_int(cfg.extra, "seed", 0)
    raw_noise = cfg.extra.get("noise")
    if raw_noise is not None and not isinstance(raw_noise, Mapping):
        raise ValueError(f"extra.noise must be a mapping of NoiseSpec fields, got {raw_noise!r}")
    noise = None if raw_noise is None else NoiseSpec.model_validate(raw_noise)
    if task == "er_judge":
        return MockERJudge(oracle, noise=noise, seed=seed, task=task)
    if task == "er_annotate":
        return MockERCaptioner(oracle, noise=noise, seed=seed, task=task)
    if task == "er_agent":  # also an ERAgentReasoner (agent_turn); same options as the factory
        extra = cfg.extra
        strict = extra.get("strict_signatures", False)
        if not isinstance(strict, bool):
            raise ValueError(f"extra.strict_signatures must be a bool, got {strict!r}")
        return MockERAgent(
            oracle,
            noise=noise,
            seed=seed,
            task=task,
            max_attempts=_extra_int(extra, "max_attempts", 2),
            search_calls=_extra_int(extra, "search_calls", 2),
            strict_signatures=strict,
            invalid_call_every=_extra_int(extra, "invalid_call_every", 0),
            provider_error_every=_extra_int(extra, "provider_error_every", 0),
            provider_error_class=provider_error_class_extra(extra),
        )
    return MockEmbodiedReasoner(oracle, noise=noise, seed=seed, task=task)


def build_mock_provider(
    task: str, cfg: ProviderTaskConfig, *, oracle: ERMockOracle | None = None
) -> Provider:
    """Build the mock provider for ``task`` from its config row (``cfg.tier`` must be ``mock``).

    The embedders need ``cfg.dims``. ``ts_embed`` also honours optional ``extra`` keys
    ``window_len``, ``sample_rate_hz`` and ``channels`` (defaults 100, 50.0, 16). The six ER tasks
    (``er_bench``, ``er_judge``, ``er_annotate``, ``media_query``, ``er_agent``, ``er_baseline``)
    build the ER mock of ``providers/mock_er.py`` (extra keys ``seed`` and ``noise``); ``oracle``
    (ground-truth answers injected by L3 or a test) is accepted for those tasks only. ``casp_gen``
    builds the scripted ``MockPolicyGenerator`` (``providers/mock_policy.py``; extra keys ``mode``,
    ``scripts``, ``default``).
    """
    if cfg.tier is not Tier.MOCK:
        raise ValueError(
            f"build_mock_provider requires tier 'mock', got {cfg.tier.value!r} for task {task!r}"
        )
    if oracle is not None and task not in _ER_MOCK_TASKS:
        raise ValueError(f"an oracle can only be injected into an ER task, not {task!r}")
    if task in _ER_MOCK_TASKS:
        return _build_er_mock(task, cfg, oracle)
    if task in ("text_embed", "video_embed", "ts_embed"):
        if cfg.dims is None:
            raise ValueError(f"{task}: the mock embedder requires dims")
        if task == "text_embed":
            return MockTextEmbedder(cfg.dims, task=task)
        if task == "video_embed":
            return MockImageTextEmbedder(cfg.dims, task=task)
        return MockTSEmbedder(
            cfg.dims,
            window_len=_extra_int(cfg.extra, "window_len", 100),
            sample_rate_hz=_extra_number(cfg.extra, "sample_rate_hz", 50.0),
            channels=_extra_int(cfg.extra, "channels", 16),
            task=task,
        )
    if task == "captioner":
        return MockCaptioner(task=task)
    if task in ("router_llm", "router_llm_fallback"):
        return MockStructuredLLM(task=task)
    if task == "judge":
        return MockJudge(task=task)
    if task == "casp_gen":
        return build_mock_policy_generator(cfg, task=task)
    raise ValueError(f"unknown provider task {task!r}")


def build_mock_providers(providers_config: ProvidersConfig) -> dict[str, Provider]:
    """Build a mock provider for every configured task; any non-mock row raises ``ValueError``."""
    return {name: build_mock_provider(name, cfg) for name, cfg in providers_config.tasks().items()}
